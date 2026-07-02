# pixel_frames → VAE encode → latents → 노이즈 추가 → UNet(3D, T2V) → SDS gradient → loss
# gradient는 반대 방향으로:
# loss.backward() → latents → VAE decode 역방향 → pixel_frames → DiffVG 역방향 → delta.grad
import torch
import torch.nn.functional as F
import torch.nn as nn


def sds_loss(
    unet: nn.Module,
    vae: nn.Module,
    scheduler,
    pixel_frames: torch.Tensor,    # (T, 3, H, W), range [0, 1], float32
    text_embeddings: torch.Tensor, # (2, 77, 768) — [uncond, cond]
    guidance_scale: float = 30.0,   # SDS: 30 (local) / 40 (global) — 9.0은 generation용
    t_range: tuple = (0.4, 0.98),  # (0.4, 0.8)이었으나 고노이즈 구간 포함으로 수정
    model_resolution: int = 256,   # ModelScope native training resolution
) -> torch.Tensor:
    """
    DreamFusion SDS loss for ModelScope T2V.

    Gradient flow:
      delta (nn.Parameter)
        → apply_delta → DiffVG render → pixel_frames (T,3,H,W)
        → VAE encode  → latents (1,C_l,T,h,w)
        → [no_grad] add noise → UNet → noise_pred
        → SDS gradient = w(t) * (noise_pred - noise)
        → loss = 0.5 * ||latents - (latents - grad).detach()||^2
        → .backward() → delta.grad populated

    UNet is frozen throughout; gradient flows only through:
        latents → pixel_frames → delta
    """
    device = pixel_frames.device
    dtype  = next(unet.parameters()).dtype  # typically float16

    # ── 1. pixel → latent ─────────────────────────────────────
    # torch.no_grad() 없음!! — gradient must flow back to delta
    # DiffVG는 픽셀값을 0~1로 출력하는데, VAE는 -1~1 입력을 기대해서 범위 변환.
    frames_norm = pixel_frames * 2.0 - 1.0  # [0,1] → [-1,1], (T,3,H,W)

    # Resize to model's training resolution if canvas_size differs
    if frames_norm.shape[-1] != model_resolution:
        frames_norm = F.interpolate(
            frames_norm,
            size=(model_resolution, model_resolution),
            mode='bilinear',
            align_corners=False,
        )

    # VAE: (T,3,H,W) → (T,C_l,h,w)
    # .mean instead of .sample() for deterministic, cleaner gradients
    # -> 랜덤성이 없어서 gradient가 더 안정적으로 흐름!
    latents = vae.encode(frames_norm.to(dtype)).latent_dist.mean
    # 이 이미지는 latent 공간에서 대충 이 근처에 있음.-> 그 느낌을 가장 대표하는 중심값 뽑기 z = mu
    latents = latents * vae.config.scaling_factor # Stable Diffusion 계열 VAE latent scale에 맞추는 보정 

    # Rearrange to video format for UNet3D: (T,C_l,h,w) → (1,C_l,T,h,w)
    latents = latents.permute(1, 0, 2, 3).unsqueeze(0)

    # ── 2. random timestep ────────────────────────────────────
    # 매 iter마다 t를 랜덤으로 뽑는 게 DreamFusion의 핵심 아이디어
    # 노이즈가 많이 섞임 -> 큰 구조 신호 강함
    # 노이즈가 조금만 섞임 -> 디테일, 로컬한 수정 신호는 강함
    num_steps = scheduler.config.num_train_timesteps
    t = torch.randint(
        int(t_range[0] * num_steps),
        int(t_range[1] * num_steps),
        (1,), device=device,
    )

    # ── 3. add noise & UNet forward (frozen) ──────────────────
    noise = torch.randn_like(latents)
    # UNet 파라미터는 업데이트 안 됨
    with torch.no_grad():
        latents_noisy = scheduler.add_noise(latents, noise, t)

        # CFG: concat [uncond, cond] along batch dim
        latents_input = torch.cat([latents_noisy] * 2)  # (2,C_l,T,h,w)
        noise_pred = unet(
            latents_input,
            t.expand(2),
            encoder_hidden_states=text_embeddings,
        ).sample                                          # (2,C_l,T,h,w)
    # CFG(Classifier-Free Guidance)
    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

    # ── 4. w(t) = 1 - alpha_cumprod[t] ───────────────────────
    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype) # 원본 latent가 얼마나 남아 있는지
    w = (1.0 - alphas_cumprod[t]).view(1, 1, 1, 1, 1) # 노이즈가 얼마나 섞였는지
    # t가 클수록(노이즈 많을수록) w가 커져서 gradient 신호가 강해짐

    # ── 5. SDS loss ───────────────────────────────────────────
    # grad is the constant SDS signal (all components are from no_grad)
    # ∂loss/∂latents = latents - target = grad
    # → flows back through VAE → DiffVG → delta
    grad   = w * (noise_pred - noise)          # constant, no grad_fn
    target = (latents - grad).detach()         # constant target
    loss   = 0.5 * F.mse_loss(
        latents.float(), target.float(), reduction='mean'
    )

    return loss
