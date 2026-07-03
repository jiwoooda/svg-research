# VMC (Video Motion Customization) 방식의 3가지 loss 전략
#
# 공통 배경:
#   현재 SDS는 UNet 최종 출력(noise_pred) 전체에서 gradient를 가져옴
#   → appearance(공간) 신호 + motion(시간) 신호가 섞여서 delta에 전달됨
#   SVG는 외관이 고정이므로 motion 신호만 순수하게 delta로 보내는 게 목표
#
# 세 전략 비교:
#   A-1: SDS gradient에서 T축 평균(appearance 성분)을 제거 → motion gradient만 남김
#   A-2: SDS + temporal attention feature를 text-guidance와 직접 정렬
#   A-3: SDS + latent 공간에서 kinematic smoothness (등속 운동 유도)
#
# gradient 경로 (세 전략 공통):
#   loss → latents → VAE decode 역방향 → pixel_frames → DiffVG 역방향 → delta.grad

import re
import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import Literal


# ── Temporal Attention Hook Manager ──────────────────────────────────────────

def _is_temporal_attn(name: str) -> bool:
    """
    UNet 레이어 이름이 temporal attention 최상위 블록인지 판별.
    하위 sub-module이 아닌 블록 단위만 hook해야 feature가 중복 캡처되지 않음.

    ModelScope T2V 기준 해당 레이어:
        down_blocks.*.temp_attentions.N   (TransformerTemporalModel)
        mid_block.temp_attentions.N
        up_blocks.*.temp_attentions.N
        transformer_in                    (초기 temporal transformer)
    """
    n = name.lower()
    # temp_attentions.N — 숫자로 끝나는 블록만 (sub-module 제외)
    if re.search(r'temp_attentions\.\d+$', n):
        return True
    # transformer_in — 최상위 이름만 (하위 레이어 제외)
    if n == 'transformer_in':
        return True
    return False


class TemporalHookManager:
    """
    UNet의 temporal attention 레이어 출력을 캡처하는 hook manager.

    사용법:
        manager = TemporalHookManager(unet)    # 학습 시작 전 1회
        manager.clear()                        # 매 iter forward 전
        unet(...)                              # forward 시 자동으로 캡처
        feats = manager.captured               # 캡처된 feature dict
        manager.remove()                       # 학습 종료 후 정리
    """

    def __init__(self, unet: nn.Module, verbose: bool = True):
        self.captured: dict[str, torch.Tensor] = {}
        self.handles: list = []
        self._names: list[str] = []

        for name, module in unet.named_modules():
            if _is_temporal_attn(name):
                self.handles.append(
                    module.register_forward_hook(self._make_hook(name))
                )
                self._names.append(name)

        if verbose:
            if self._names:
                print(f"[TemporalHookManager] {len(self._names)}개 temporal attention 레이어 hook 등록:")
                for n in self._names:
                    print(f"  · {n}")
            else:
                print("[TemporalHookManager] WARNING: temporal attention 레이어를 찾지 못했습니다")
                print("  → python train_delta_pipeline.py --inspect_unet 으로 레이어 이름 확인")

    def _make_hook(self, name: str):
        def hook(module, input, output):
            # output이 tuple인 경우 (attn_output, weights) 중 첫 번째만 저장
            feat = output[0] if isinstance(output, (tuple, list)) else output
            self.captured[name] = feat
        return hook

    def clear(self):
        """매 iter forward 전에 호출해서 이전 캡처 초기화"""
        self.captured.clear()

    def remove(self):
        """학습 종료 후 hook 해제"""
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @property
    def n_layers(self) -> int:
        return len(self._names)

    def split_cfg(self) -> tuple[dict, dict]:
        """
        CFG 배치(batch=2, 순서: [uncond, cond])에서 uncond/cond feature 분리.
        unet(cat([latents]*2), ...) forward 이후에 호출.
        """
        uncond, cond = {}, {}
        for k, v in self.captured.items():
            half = v.shape[0] // 2
            uncond[k] = v[:half]
            cond[k]   = v[half:]
        return uncond, cond


# ── 공통 유틸 ─────────────────────────────────────────────────────────────────

def _encode_latents(
    vae, pixel_frames: torch.Tensor,
    model_resolution: int = 256,
    dtype=torch.float16,
) -> torch.Tensor:
    """
    pixel_frames (T,3,H,W) → latents (1,C,T,h,w)
    gradient 유지: delta → pixel_frames → VAE encode → latents
    """
    frames = pixel_frames * 2.0 - 1.0  # [0,1] → [-1,1]
    if frames.shape[-1] != model_resolution:
        frames = F.interpolate(
            frames, (model_resolution, model_resolution),
            mode='bilinear', align_corners=False,
        )
    # .mean: 결정적, gradient 안정적
    latents = vae.encode(frames.to(dtype)).latent_dist.mean
    latents = latents * vae.config.scaling_factor
    return latents.permute(1, 0, 2, 3).unsqueeze(0)  # (1,C,T,h,w)


def _add_noise_with_grad(
    latents: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    scheduler,
) -> torch.Tensor:
    """
    scheduler.add_noise를 수동 계산해서 latents의 gradient 연결을 유지.
    (scheduler.add_noise 내부는 no_grad 맥락에서 안전하지 않음)

    수식: sqrt(alpha_t) * latents + sqrt(1 - alpha_t) * noise
    """
    alphas   = scheduler.alphas_cumprod.to(latents.device, latents.dtype)
    sqrt_a   = alphas[t].sqrt().view(1, 1, 1, 1, 1)
    sqrt_1ma = (1.0 - alphas[t]).sqrt().view(1, 1, 1, 1, 1)
    return sqrt_a * latents + sqrt_1ma * noise


# ── A-1: Temporal-only SDS ────────────────────────────────────────────────────

def loss_a1(
    unet: nn.Module, vae: nn.Module, scheduler,
    pixel_frames: torch.Tensor,
    text_embeddings: torch.Tensor,
    guidance_scale: float = 9.0,    # ModelScope T2V 파이프라인 기본값
    t_range: tuple = (0.4, 0.98),
    model_resolution: int = 256,
) -> torch.Tensor:
    """
    A-1: Temporal-only SDS

    아이디어:
        SDS gradient의 T축 평균 = 모든 프레임에 공통인 신호 = appearance
        T축 평균을 제거하면 프레임 간 차이 신호만 남음 = motion

        grad_full     = w(t) * (noise_pred - noise)       # (1,C,T,h,w)
        grad_temporal = grad_full - mean(grad_full, dim=T) # T평균 제거
        loss          = 0.5 * ||latents - (latents - grad_temporal).detach()||^2

    hook 불필요, UNet forward 1회로 기존 SDS와 동일한 비용.
    """
    device = pixel_frames.device
    dtype  = next(unet.parameters()).dtype

    latents   = _encode_latents(vae, pixel_frames, model_resolution, dtype)
    num_steps = scheduler.config.num_train_timesteps
    t = torch.randint(
        int(t_range[0] * num_steps), int(t_range[1] * num_steps),
        (1,), device=device,
    )
    noise = torch.randn_like(latents)

    with torch.no_grad():
        latents_noisy = scheduler.add_noise(latents, noise, t)
        inp        = torch.cat([latents_noisy] * 2)
        noise_pred = unet(
            inp, t.expand(2), encoder_hidden_states=text_embeddings,
        ).sample

    noise_pred_u, noise_pred_c = noise_pred.chunk(2)
    noise_pred = noise_pred_u + guidance_scale * (noise_pred_c - noise_pred_u)

    alphas    = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    w         = (1.0 - alphas[t]).view(1, 1, 1, 1, 1)

    grad_full = w * (noise_pred - noise)
    grad_temp = grad_full - grad_full.mean(dim=2, keepdim=True)  # T축 평균 제거
    target    = (latents - grad_temp).detach()

    return 0.5 * F.mse_loss(latents.float(), target.float())


# ── A-2: SDS + Temporal Feature Alignment ────────────────────────────────────

def loss_a2(
    unet: nn.Module, vae: nn.Module, scheduler,
    pixel_frames: torch.Tensor,
    text_embeddings: torch.Tensor,
    hook_manager: TemporalHookManager,
    temporal_lambda: float = 0.1,
    guidance_scale: float = 9.0,    # ModelScope T2V 파이프라인 기본값
    t_range: tuple = (0.4, 0.98),
    model_resolution: int = 256,
) -> torch.Tensor:
    """
    A-2: SDS + Temporal Feature Alignment

    아이디어:
        temporal attention feature = "이 영상이 어떤 motion 패턴을 갖는가"를 인코딩
        → CFG로 text가 원하는 motion feature 방향을 계산 (타겟)
        → 렌더링된 SVG latent의 temporal feature가 이 타겟을 향하도록 loss 추가

    Forward 1 (no_grad):
        CFG 배치 → hook이 [uncond, cond] temporal feature 캡처
        → CFG guidance: feat_uncond + scale * (feat_cond - feat_uncond) (타겟, detach)

    Forward 2 (latents에 gradient 연결):
        noisy latents (grad_fn 있음) + cond만 → UNet forward
        → hook이 temporal feature 캡처 (latents까지 gradient 연결됨)

    loss = SDS_loss + λ * MSE(temporal_feat_rendered, temporal_feat_guided)

    gradient 경로 (temporal loss):
        temporal_feat_rendered → latents_noisy_grad → latents → VAE → DiffVG → delta

    주의: Forward 2에서 UNet 활성화값이 일부 저장됨 (latents 경로만) → A-1/A-3보다 VRAM 소비 증가
    """
    if hook_manager.n_layers == 0:
        print("[A-2] temporal layers 없음 → A-1으로 fallback")
        return loss_a1(unet, vae, scheduler, pixel_frames, text_embeddings,
                       guidance_scale, t_range, model_resolution)

    device = pixel_frames.device
    dtype  = next(unet.parameters()).dtype

    latents   = _encode_latents(vae, pixel_frames, model_resolution, dtype)
    num_steps = scheduler.config.num_train_timesteps
    t = torch.randint(
        int(t_range[0] * num_steps), int(t_range[1] * num_steps),
        (1,), device=device,
    )
    # 두 forward pass에서 동일한 noise 공유 (일관된 비교를 위해)
    noise = torch.randn_like(latents.detach())

    # ── Forward 1: no_grad, CFG temporal feature guidance 계산 ──────────
    hook_manager.clear()
    with torch.no_grad():
        latents_noisy = scheduler.add_noise(latents, noise, t)
        inp        = torch.cat([latents_noisy] * 2)
        noise_pred = unet(
            inp, t.expand(2), encoder_hidden_states=text_embeddings,
        ).sample

    feats_u, feats_c = hook_manager.split_cfg()
    temporal_guidance = {
        k: (feats_u[k] + guidance_scale * (feats_c[k] - feats_u[k])).detach()
        for k in feats_u
    }

    # SDS 계산 (Forward 1 결과 재사용)
    noise_pred_u, noise_pred_c = noise_pred.chunk(2)
    noise_pred_cfg = noise_pred_u + guidance_scale * (noise_pred_c - noise_pred_u)
    alphas = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    w      = (1.0 - alphas[t]).view(1, 1, 1, 1, 1)
    grad   = w * (noise_pred_cfg - noise)
    target = (latents - grad).detach()
    sds    = 0.5 * F.mse_loss(latents.float(), target.float())

    # ── Forward 2: gradient 연결, cond only ──────────────────────────────
    hook_manager.clear()
    latents_noisy_grad = _add_noise_with_grad(latents, noise, t, scheduler)
    cond_emb = text_embeddings[1:2]  # (1,77,768) cond only
    unet(latents_noisy_grad, t, encoder_hidden_states=cond_emb)

    # temporal feature loss
    feat_loss = torch.tensor(0.0, device=device)
    n = 0
    for k, feat_grad in hook_manager.captured.items():
        if k not in temporal_guidance:
            continue
        tgt = temporal_guidance[k]
        if tgt.shape[0] != feat_grad.shape[0]:
            tgt = tgt[:feat_grad.shape[0]]
        feat_loss = feat_loss + F.mse_loss(feat_grad.float(), tgt.float())
        n += 1

    if n > 0:
        feat_loss = feat_loss / n

    return sds + temporal_lambda * feat_loss


# ── A-3: SDS + Kinematic Smoothness ──────────────────────────────────────────

def loss_a3(
    unet: nn.Module, vae: nn.Module, scheduler,
    pixel_frames: torch.Tensor,
    text_embeddings: torch.Tensor,
    temporal_lambda: float = 0.1,
    guidance_scale: float = 9.0,    # ModelScope T2V 파이프라인 기본값
    t_range: tuple = (0.4, 0.98),
    model_resolution: int = 256,
) -> torch.Tensor:
    """
    A-3: SDS + Kinematic Smoothness

    아이디어:
        latent 공간에서 연속 프레임 간 가속도(속도 변화)를 패널티로 부여.
        연기 상승, 불꽃 흔들림 같은 자연스러운 motion은 갑작스러운 속도 변화 없이
        부드럽게 진행되어야 함 → 가속도를 최소화하면 등속에 가까운 motion 유도.

        train_delta_pipeline.py의 --smooth_w는 delta(파라미터) 공간에서 smoothness 제어.
        A-3은 latent 공간에서 제어 → 더 semantic한 수준.

        velocity     = latents[:,:,1:] - latents[:,:,:-1]     # 프레임 간 이동
        acceleration = velocity[:,:,1:] - velocity[:,:,:-1]   # 속도 변화
        loss = SDS_loss + λ * ||acceleration||^2

    hook 불필요, UNet forward 1회로 기존 SDS와 동일한 비용.
    """
    device = pixel_frames.device
    dtype  = next(unet.parameters()).dtype

    latents   = _encode_latents(vae, pixel_frames, model_resolution, dtype)
    num_steps = scheduler.config.num_train_timesteps
    t = torch.randint(
        int(t_range[0] * num_steps), int(t_range[1] * num_steps),
        (1,), device=device,
    )
    noise = torch.randn_like(latents)

    with torch.no_grad():
        latents_noisy = scheduler.add_noise(latents, noise, t)
        inp        = torch.cat([latents_noisy] * 2)
        noise_pred = unet(
            inp, t.expand(2), encoder_hidden_states=text_embeddings,
        ).sample

    noise_pred_u, noise_pred_c = noise_pred.chunk(2)
    noise_pred = noise_pred_u + guidance_scale * (noise_pred_c - noise_pred_u)

    alphas = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    w      = (1.0 - alphas[t]).view(1, 1, 1, 1, 1)
    grad   = w * (noise_pred - noise)
    target = (latents - grad).detach()
    sds    = 0.5 * F.mse_loss(latents.float(), target.float())

    # latents: (1, C, T, h, w)
    velocity     = latents[:, :, 1:] - latents[:, :, :-1]    # (1,C,T-1,h,w)
    acceleration = velocity[:, :, 1:] - velocity[:, :, :-1]  # (1,C,T-2,h,w)
    kinematic    = acceleration.float().pow(2).mean()

    return sds + temporal_lambda * kinematic


# ── 통합 인터페이스 ────────────────────────────────────────────────────────────

def vmc_loss(
    unet: nn.Module, vae: nn.Module, scheduler,
    pixel_frames: torch.Tensor,
    text_embeddings: torch.Tensor,
    mode: Literal['a1', 'a2', 'a3'] = 'a1',
    hook_manager: TemporalHookManager | None = None,
    temporal_lambda: float = 0.1,
    guidance_scale: float = 9.0,    # ModelScope T2V 파이프라인 기본값
    t_range: tuple = (0.4, 0.98),
    model_resolution: int = 256,
) -> torch.Tensor:
    """
    VMC loss 통합 인터페이스.

    Args:
        mode:           'a1' | 'a2' | 'a3'
        hook_manager:   mode='a2'일 때 필수
        temporal_lambda: A-2, A-3에서 보조 loss 가중치
    """
    common = dict(
        guidance_scale=guidance_scale,
        t_range=t_range,
        model_resolution=model_resolution,
    )
    if mode == 'a1':
        return loss_a1(unet, vae, scheduler, pixel_frames, text_embeddings, **common)
    elif mode == 'a2':
        assert hook_manager is not None, "mode='a2'는 hook_manager가 필요합니다"
        return loss_a2(unet, vae, scheduler, pixel_frames, text_embeddings,
                       hook_manager, temporal_lambda=temporal_lambda, **common)
    elif mode == 'a3':
        return loss_a3(unet, vae, scheduler, pixel_frames, text_embeddings,
                       temporal_lambda=temporal_lambda, **common)
    else:
        raise ValueError(f"알 수 없는 mode: {mode!r}  (선택: 'a1', 'a2', 'a3')")
