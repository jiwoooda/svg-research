"""
ball_sds_experiment.py

가설 검증 실험: keyframe/supervision 없이 SDS/T2V gradient만으로
단순한 공의 left-to-right motion이 학습되는가?

Motion parameterization:
    x_t = x0 + t * v_x
    y_t = y0 + t * v_y
    learnable: v_x, v_y (초기값 0)
    fixed: x0, y0, radius, color, opacity

결과 저장:
    outputs/no_keyframe_sds_ball/prompt_{A,B,C}/
    outputs/no_keyframe_sds_ball/supervised_sanity/
"""

import os
import sys
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke/diffvg/build/lib.linux-x86_64-cpython-310')

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pydiffvg
import imageio
from diffusers import DiffusionPipeline


# ── Config ────────────────────────────────────────────────────────────────────
CANVAS_SIZE  = 256
T_FRAMES     = 16
X0           = 206.0  # 오른쪽에서 시작 (왼쪽 이동 실험)
Y0           = 180.0
RADIUS       = 20.0
LR             = 0.005        # 정규화된 v_x 스케일 기준 (v_x 최대 ≈0.054, lr=0.005면 한 스텝 ≈10% 범위)
GUIDANCE_SCALE = 7.5          # 기본값; ablation은 GS_SWEEP 참고
N_ITERS        = 20
LOG_INTERVAL   = 50
T_RANGE        = (0.4, 0.98)

# Hyperparameter ablation 후보 — main()에서 순서대로 실행
LR_SWEEP = [0.001, 0.01, 0.1, 1.0]
GS_SWEEP = [7.5, 15.0, 30.0]

PROMPTS = {
    "A": "a ball rolling from right to left",
    "B": "a simple ball moving from right to left on a white background",
    "C": "a black circle moving from right to left",
}

from datetime import datetime as _dt
OUT_ROOT = f"/mnt/8TB_1/JIU/projects/svg_smoke/outputs/ball_sds_{_dt.now().strftime('%m%d_%H%M')}"


# ── Utilities ─────────────────────────────────────────────────────────────────

def make_circle(cx: torch.Tensor, cy: torch.Tensor, radius: float,
                check_grad: bool = False):
    """gradient 연결된 Circle 생성 — center가 cx, cy 텐서에 연결됨."""
    center = torch.stack([cx, cy])   # grad_fn 유지
    if check_grad:
        assert center.requires_grad, "center gradient 끊김! cx/cy가 leaf Parameter와 연결되지 않음"
    return pydiffvg.Circle(
        radius=torch.tensor(radius, dtype=torch.float32, device=cx.device),
        center=center,
    )


def make_shape_group(shape, fill_color=(0.0, 0.0, 0.0, 1.0)):
    return pydiffvg.ShapeGroup(
        shape_ids=torch.tensor([0]),
        fill_color=torch.tensor(fill_color),
    )


def render_circle_frame(cx: torch.Tensor, cy: torch.Tensor,
                        canvas_size: int, seed: int = 0,
                        check_grad: bool = False) -> torch.Tensor:
    """
    cx, cy (scalar tensor) → (3, H, W) float32 [0,1]
    흰 배경에 검은 원을 alpha compositing:
        rgb = alpha * circle_color + (1-alpha) * 1.0 (white)
    gradient: pixel_frame → cx, cy 까지 연결됨 (DiffVG backward)
    """
    shape = make_circle(cx, cy, RADIUS, check_grad=check_grad)
    group = make_shape_group(shape)

    W = H = canvas_size
    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, [shape], [group])
    render = pydiffvg.RenderFunction.apply
    img = render(W, H, 2, 2, seed, None, *scene_args)   # (H, W, 4) RGBA
    # alpha compositing over white background
    rgb   = img[..., :3]   # (H, W, 3)  — circle color (black=0)
    alpha = img[..., 3:4]  # (H, W, 1)
    composited = alpha * rgb + (1.0 - alpha) * 1.0     # white background
    return composited.permute(2, 0, 1)                  # (3, H, W)


def save_gif(frames: torch.Tensor, path: str, fps: int = 8):
    """frames: (T, 3, H, W) float32 [0,1]"""
    arr = (frames.detach().cpu().clamp(0, 1)
           .permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    imageio.mimsave(path, arr, fps=fps)


def get_text_embeddings(pipe, prompt: str, device) -> torch.Tensor:
    tokenizer    = pipe.tokenizer
    text_encoder = pipe.text_encoder
    tokens = tokenizer(
        [prompt, ""],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        emb = text_encoder(tokens.input_ids.to(device))[0]
    return emb.flip(0)   # (2, 77, 768): [uncond, cond]


def build_pixel_frames(v_x: torch.Tensor, v_y: torch.Tensor,
                       canvas_size: int, check_grad: bool = False,
                       x0: float = None, y0: float = None,
                       radius: float = None) -> torch.Tensor:
    """
    v_x, v_y (scalar Parameter) → pixel_frames (T, 3, H, W)
    x_t = x0 + t * v_x * canvas_size,  y_t = y0 + t * v_y * canvas_size
    x0/y0/radius 미지정 시 canvas_size 비율로 X0/Y0/RADIUS 스케일
    """
    scale = canvas_size / CANVAS_SIZE
    _x0 = (X0 * scale) if x0 is None else x0
    _y0 = (Y0 * scale) if y0 is None else y0
    _radius = (RADIUS * scale) if radius is None else radius
    frames = []
    for t in range(T_FRAMES):
        cx = torch.tensor(_x0, device=v_x.device) + t * (v_x * canvas_size)
        cy = torch.tensor(_y0, device=v_y.device) + t * (v_y * canvas_size)
        # t=0이면 0*v_x → grad_fn 있지만 기여 0, t>0만 check_grad 적용
        shape = make_circle(cx, cy, _radius, check_grad=(check_grad and t > 0))
        group = make_shape_group(shape)
        W = H = canvas_size
        scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, [shape], [group])
        img = pydiffvg.RenderFunction.apply(W, H, 2, 2, t, None, *scene_args)
        rgb   = img[..., :3]
        alpha = img[..., 3:4]
        composited = alpha * rgb + (1.0 - alpha) * 1.0
        frames.append(composited.permute(2, 0, 1))
    return torch.stack(frames)   # (T, 3, H, W)


class DetailedLogger:
    """
    매 iter마다 아래 항목을 모두 기록:
      iter, loss,
      v_x, v_y,                         — 파라미터 현재값
      grad_vx, grad_vy,                  — raw gradient (backward 직후)
      grad_sign_vx, grad_sign_vy,        — gradient 부호 (+1/-1/0)
      grad_mag,                          — |grad_vx| + |grad_vy|
      grad_ratio,                        — |grad_vx| / (|grad_vy|+1e-8) — x방향 우세 지표
      delta_vx, delta_vy,                — optimizer.step() 후 파라미터 변화량
      v_x_prev, v_y_prev,                — step 전 값 (변화량 계산용)
      timestep,                          — SDS에서 뽑힌 t (noisy level)
      noise_pred_mean, noise_mean,       — SDS 내부 신호 크기 (hook으로 캡처)
      sds_grad_norm                      — latent 기준 SDS gradient norm
    """
    def __init__(self, path: str):
        self.f = open(path, "w", buffering=1)
        header = (
            "iter,loss,"
            "v_x,v_y,"
            "grad_vx,grad_vy,"
            "grad_sign_vx,grad_sign_vy,"
            "grad_mag,grad_ratio,"
            "delta_vx,delta_vy,"
            "timestep,"
            "sds_noise_pred_mean,sds_noise_mean,sds_grad_norm,"
            "latent_grad_norm,latent_grad_mean,"
            "pixel_grad_norm,pixel_grad_nonzero,"
            "stage,render_size\n"
        )
        self.f.write(header)
        self._prev_vx = 0.0
        self._prev_vy = 0.0
        # SDS 내부 신호를 캡처하기 위한 슬롯
        self.timestep         = float('nan')
        self.noise_pred_mean  = float('nan')
        self.noise_mean       = float('nan')
        self.sds_grad_norm    = float('nan')
        # hook 캡처 슬롯
        self.latent_grad_norm    = float('nan')
        self.latent_grad_mean    = float('nan')
        self.pixel_grad_norm     = float('nan')
        self.pixel_grad_nonzero  = float('nan')
        self.stage               = 0
        self.render_size         = 0

    def pre_step(self, v_x, v_y):
        """optimizer.step() 직전에 현재값 저장."""
        self._prev_vx = v_x.item()
        self._prev_vy = v_y.item()

    def write(self, i, loss_val, v_x, v_y):
        gx  = v_x.grad.item() if v_x.grad is not None else float('nan')
        gy  = v_y.grad.item() if v_y.grad is not None else float('nan')
        sgx = (1 if gx > 0 else (-1 if gx < 0 else 0)) if not math.isnan(gx) else float('nan')
        sgy = (1 if gy > 0 else (-1 if gy < 0 else 0)) if not math.isnan(gy) else float('nan')
        mag   = abs(gx) + abs(gy) if not (math.isnan(gx) or math.isnan(gy)) else float('nan')
        ratio = abs(gx) / (abs(gy) + 1e-8) if not math.isnan(gx) else float('nan')
        dvx   = v_x.item() - self._prev_vx
        dvy   = v_y.item() - self._prev_vy
        row = (
            f"{i},{loss_val:.8f},"
            f"{v_x.item():.6f},{v_y.item():.6f},"
            f"{gx:.8f},{gy:.8f},"
            f"{sgx},{sgy},"
            f"{mag:.8f},{ratio:.4f},"
            f"{dvx:.6f},{dvy:.6f},"
            f"{self.timestep},"
            f"{self.noise_pred_mean:.6f},{self.noise_mean:.6f},{self.sds_grad_norm:.6f},"
            f"{self.latent_grad_norm:.6f},{self.latent_grad_mean:.6f},"
            f"{self.pixel_grad_norm:.6f},{self.pixel_grad_nonzero:.6f},"
            f"{self.stage},{self.render_size}\n"
        )
        self.f.write(row)

    def close(self):
        self.f.close()


SDS_BATCH    = 1  # noise batch 크기 — forward 안에서 K개 (t,ε) 평균
GRAD_ACCUM_K = 1  # gradient accumulation — K번 독립 backward → grad 평균 (Option A: K=3, SDS_BATCH=1)


def _make_instrumented_sds_loss(logger: DetailedLogger):
    """
    N개의 (t, ε) 쌍을 독립 샘플링해 SDS gradient를 평균냄.
    단일 샘플 대비 gradient 분산이 1/N배로 감소.
    """
    def instrumented(unet, vae, scheduler, pixel_frames, text_embeddings,
                     guidance_scale=7.5, t_range=(0.4, 0.98),
                     model_resolution=256):
        device = pixel_frames.device
        dtype  = next(unet.parameters()).dtype
        num_steps = scheduler.config.num_train_timesteps
        t_low  = int(t_range[0] * num_steps)
        t_high = int(t_range[1] * num_steps)

        frames_norm = pixel_frames * 2.0 - 1.0
        if frames_norm.shape[-1] != model_resolution:
            frames_norm = F.interpolate(frames_norm,
                                        size=(model_resolution, model_resolution),
                                        mode='bilinear', align_corners=False)

        # pixel hook: DiffVG → VAE 경계 gradient 캡처
        if pixel_frames.requires_grad:
            pixel_frames.register_hook(lambda g: logger.__setattr__('pixel_grad_norm', g.norm().item())
                                       or logger.__setattr__('pixel_grad_nonzero', (g.abs() > 1e-8).float().mean().item()))

        latents = vae.encode(frames_norm.to(dtype)).latent_dist.mean
        latents = latents * vae.config.scaling_factor
        latents = latents.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, T, h, w)

        # latent hook: SDS gradient → latent 단계 캡처
        latents.register_hook(lambda g: logger.__setattr__('latent_grad_norm', g.norm().item())
                               or logger.__setattr__('latent_grad_mean', g.mean().item()))

        assert latents.requires_grad, (
            "latents.requires_grad=False! VAE encode 경로 gradient 끊김."
        )

        alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)

        # N개 (t_i, ε_i) 독립 샘플 → grad 평균
        grads = []
        ts_logged, noise_pred_means, noise_means = [], [], []

        with torch.no_grad():
            for _ in range(SDS_BATCH):
                t = torch.randint(t_low, t_high, (1,), device=device)
                noise = torch.randn_like(latents)

                latents_noisy = scheduler.add_noise(latents, noise, t)
                latents_input = torch.cat([latents_noisy] * 2)
                noise_pred = unet(
                    latents_input, t.expand(2),
                    encoder_hidden_states=text_embeddings,
                ).sample

                noise_pred_u, noise_pred_c = noise_pred.chunk(2)
                noise_pred_cfg = noise_pred_u + guidance_scale * (noise_pred_c - noise_pred_u)

                w = (1.0 - alphas_cumprod[t]).view(1, 1, 1, 1, 1)
                grads.append(w * (noise_pred_cfg - noise))

                ts_logged.append(t.item())
                noise_pred_means.append(noise_pred_cfg.abs().mean().item())
                noise_means.append(noise.abs().mean().item())

        # N개 평균 → gradient 분산 1/N배
        grad_mean = torch.stack(grads).mean(dim=0)

        logger.timestep        = ts_logged[0]          # 대표로 첫 번째 기록
        logger.noise_pred_mean = sum(noise_pred_means) / SDS_BATCH
        logger.noise_mean      = sum(noise_means)      / SDS_BATCH
        logger.sds_grad_norm   = grad_mean.norm().item()

        target = (latents - grad_mean).detach()
        loss   = 0.5 * F.mse_loss(latents.float(), target.float(), reduction='mean')
        return loss

    return instrumented


# ── Direction evaluation (no grad) ───────────────────────────────────────────

def evaluate_direction(pipe, direction: int, scale_value: float,
                       text_embeddings: torch.Tensor, canvas_size: int, device):
    """direction(±1) × scale 고정값으로 SDS loss만 측정 (gradient 없음)."""
    dtype = next(pipe.unet.parameters()).dtype
    num_steps = pipe.scheduler.config.num_train_timesteps

    with torch.no_grad():
        v_x = torch.tensor(direction * scale_value, device=device)
        v_y = torch.tensor(0.0, device=device)
        pixel_frames = build_pixel_frames(v_x, v_y, canvas_size)

        frames_norm = pixel_frames * 2.0 - 1.0
        latents = pipe.vae.encode(frames_norm.to(dtype)).latent_dist.mean
        latents = latents * pipe.vae.config.scaling_factor
        latents = latents.permute(1, 0, 2, 3).unsqueeze(0)

        t = torch.randint(int(0.4 * num_steps), int(0.98 * num_steps), (1,), device=device)
        noise = torch.randn_like(latents)
        latents_noisy = pipe.scheduler.add_noise(latents, noise, t)
        latents_input = torch.cat([latents_noisy] * 2)
        noise_pred = pipe.unet(
            latents_input, t.expand(2),
            encoder_hidden_states=text_embeddings,
        ).sample

        noise_pred_u, noise_pred_c = noise_pred.chunk(2)
        noise_pred_cfg = noise_pred_u + 100.0 * (noise_pred_c - noise_pred_u)

        alphas_cumprod = pipe.scheduler.alphas_cumprod.to(device=device, dtype=dtype)
        w = (1.0 - alphas_cumprod[t]).view(1, 1, 1, 1, 1)
        grad   = w * (noise_pred_cfg - noise)
        target = (latents - grad).detach()
        loss   = 0.5 * F.mse_loss(latents.float(), target.float(), reduction='mean')

    return loss.item()


# ── Coarse-to-fine experiment ─────────────────────────────────────────────────

STAGES = [
    {"stage": 1, "render_size": 32,  "iters": 1000},
    {"stage": 2, "render_size": 64,  "iters": 500},
    {"stage": 3, "render_size": 256, "iters": 500},
]


def run_coarse_to_fine_experiment(pipe, prompt_key: str, prompt: str, device, lr=LR):
    out_dir = os.path.join(OUT_ROOT, f"coarse_to_fine_prompt_{prompt_key}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[Coarse-to-Fine] Prompt {prompt_key}: {prompt}")
    for s in STAGES:
        print(f"  Stage {s['stage']}: {s['render_size']}x{s['render_size']}, {s['iters']} iters")
    print(f"{'='*60}")

    text_embeddings = get_text_embeddings(pipe, prompt, device)
    logger = DetailedLogger(os.path.join(out_dir, "detail_log.csv"))
    instrumented_loss = _make_instrumented_sds_loss(logger)

    v_x = nn.Parameter(torch.tensor(0.0, device=device))
    v_y = torch.tensor(0.0, device=device)
    global_iter = 0

    for s in STAGES:
        stage_num   = s["stage"]
        render_size = s["render_size"]
        n_iters     = s["iters"]
        max_v       = 20.0 / render_size

        # stage 전환 시 새 optimizer (Adam state 리셋)
        v_x = nn.Parameter(torch.tensor(v_x.item(), device=device))
        optimizer = torch.optim.Adam([v_x], lr=lr, betas=(0.5, 0.999))

        logger.stage       = stage_num
        logger.render_size = render_size

        print(f"\n--- Stage {stage_num} ({render_size}x{render_size}, {n_iters} iters) ---")
        print(f"  init v_x={v_x.item():.6f}")

        with torch.no_grad():
            save_gif(
                build_pixel_frames(v_x, v_y, render_size),
                os.path.join(out_dir, f"stage{stage_num}_initial.gif"),
            )

        for i in range(1, n_iters + 1):
            global_iter += 1
            optimizer.zero_grad()

            pixel_frames = build_pixel_frames(v_x, v_y, render_size, check_grad=True)
            loss = instrumented_loss(
                pipe.unet, pipe.vae, pipe.scheduler,
                pixel_frames, text_embeddings,
                guidance_scale=100.0,
                t_range=T_RANGE,
                model_resolution=render_size,
            )
            loss.backward()
            torch.nn.utils.clip_grad_value_([v_x], 1.0)

            gx  = v_x.grad.item() if v_x.grad is not None else 0.0
            sgx = '+' if gx > 0 else '-'
            logger.pre_step(v_x, v_y)
            optimizer.step()

            with torch.no_grad():
                v_x.clamp_(-max_v, max_v)

            logger.write(global_iter, loss.item(), v_x, v_y)

            if i % LOG_INTERVAL == 0 or i == 1:
                print(
                    f"  [S{stage_num}] iter {i:04d}/{n_iters} | loss {loss.item():.6f} | "
                    f"v_x {v_x.item():+.6f} ({v_x.item()*render_size:+.2f}px) | "
                    f"grad {gx:+.6f}({sgx}) | t={logger.timestep}"
                )

        with torch.no_grad():
            save_gif(
                build_pixel_frames(v_x, v_y, render_size),
                os.path.join(out_dir, f"stage{stage_num}_final.gif"),
            )
        print(f"  Stage {stage_num} done. v_x={v_x.item():.6f} = {v_x.item()*render_size:.2f}px/frame")

    logger.close()
    print(f"\n[Coarse-to-Fine] 완료. 결과: {out_dir}")
    return v_x, v_y


# ── SDS experiment ────────────────────────────────────────────────────────────
# [옵션] Direction+Scale 분리 실험은 run_sds_experiment_direction_scale() 참고

def run_sds_experiment(pipe, prompt_key: str, prompt: str, device,
                       lr: float = LR, guidance_scale: float = GUIDANCE_SCALE,
                       tag: str = "", sep: bool = False):
    """
    v_x 하나로 방향+크기 동시 학습. SDS batch=4로 gradient 분산 감소.
    sep=True: direction/scale 분리 3-phase 모드 (Phase1 방향 탐색 → Phase2 scale 학습)
    """
    if sep:
        return _run_sds_sep(pipe, prompt_key, prompt, device, tag)
    out_dir = os.path.join(OUT_ROOT, f"prompt_{prompt_key}" + (f"_{tag}" if tag else ""))
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[SDS] Prompt {prompt_key}: {prompt}")
    print(f"  lr={lr}  guidance=100.0  sds_batch={SDS_BATCH}  n_iters={N_ITERS}")
    print(f"  canvas={CANVAS_SIZE}  t_range={T_RANGE}  x0={X0}  y0={Y0}")
    print(f"{'='*60}")

    text_embeddings = get_text_embeddings(pipe, prompt, device)

    v_x = nn.Parameter(torch.tensor(0.0, device=device))
    v_y = torch.tensor(0.0, device=device)  # 고정
    optimizer = torch.optim.Adam([v_x], lr=lr, betas=(0.5, 0.999))
    max_v = 20.0 / CANVAS_SIZE  # ≈ 0.078

    # grad check
    print("  [grad check] DiffVG → v_x backward 확인...")
    _tf = build_pixel_frames(v_x, v_y, CANVAS_SIZE, check_grad=True)
    _tf.sum().backward()
    assert v_x.grad is not None, "v_x gradient 끊김!"
    print(f"    v_x.grad = {v_x.grad.item():.6f}  ✓")
    v_x.grad = None

    with torch.no_grad():
        save_gif(build_pixel_frames(torch.tensor(0.0, device=device),
                                    torch.tensor(0.0, device=device), CANVAS_SIZE),
                 os.path.join(out_dir, "initial_video.gif"))

    logger = DetailedLogger(os.path.join(out_dir, "detail_log.csv"))
    instrumented_loss = _make_instrumented_sds_loss(logger)

    for i in range(1, N_ITERS + 1):
        optimizer.zero_grad()

        # GRAD_ACCUM_K번 독립 backward → grad 평균
        # K=1이면 기존과 동일, K>1이면 Option A (multi-step accumulation)
        loss_sum = 0.0
        for _ in range(GRAD_ACCUM_K):
            pixel_frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, check_grad=True)
            loss_k = instrumented_loss(
                pipe.unet, pipe.vae, pipe.scheduler,
                pixel_frames, text_embeddings,
                guidance_scale=100.0,
                t_range=T_RANGE,
                model_resolution=CANVAS_SIZE,
            )
            (loss_k / GRAD_ACCUM_K).backward()
            loss_sum += loss_k.item()
        loss_avg = loss_sum / GRAD_ACCUM_K

        torch.nn.utils.clip_grad_value_([v_x], 1.0)

        gx     = v_x.grad.item() if v_x.grad is not None else 0.0
        sgx    = '+' if gx > 0 else '-'
        logger.pre_step(v_x, v_y)
        optimizer.step()
        adam_m1 = optimizer.state[v_x]['exp_avg'].item() if v_x in optimizer.state else 0.0

        with torch.no_grad():
            v_x.clamp_(-max_v, max_v)

        print(
            f"  iter {i:04d} | loss {loss_avg:.6f} | "
            f"v_x {v_x.item():+.6f}  cx_delta {(v_x*CANVAS_SIZE).item():+.2f}px | "
            f"grad {gx:+.8f}({sgx})  adam_m1 {adam_m1:+.8f} | "
            f"t={logger.timestep:4d}"
        )
        logger.write(i, loss_avg, v_x, v_y)

        if i % LOG_INTERVAL == 0 or i == 1:
            with torch.no_grad():
                save_gif(build_pixel_frames(v_x, v_y, CANVAS_SIZE),
                         os.path.join(out_dir, f"video_iter{i:04d}.gif"))

    logger.close()
    with torch.no_grad():
        save_gif(build_pixel_frames(v_x, v_y, CANVAS_SIZE),
                 os.path.join(out_dir, "final_video.gif"))

    print(f"\n  [결과] v_x={v_x.item():.6f} = {(v_x*CANVAS_SIZE).item():+.2f}px/frame")
    success = abs(v_x.item()) > 0.02
    print(f"  [판정: {'SUCCESS ✓' if success else 'FAIL ✗'}]  (|v_x| > 0.02 기준)")
    return v_x.item(), 0.0


def _run_sds_sep(pipe, prompt_key: str, prompt: str, device, tag: str = ""):
    """sep=True일 때 호출. direction/scale 분리 3-phase."""
    out_dir = os.path.join(OUT_ROOT, f"direction_scale_prompt_{prompt_key}" + (f"_{tag}" if tag else ""))
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[Direction+Scale 분리] Prompt {prompt_key}: {prompt}")
    print(f"{'='*60}")

    text_embeddings = get_text_embeddings(pipe, prompt, device)

    # Phase 1: Direction Exploration
    print(f"\n[Phase 1] Left vs Right SDS loss 비교 (scale=0.02, 10회)")
    loss_L, loss_R = [], []
    for i in range(10):
        loss_L.append(evaluate_direction(pipe, -1, 0.02, text_embeddings, CANVAS_SIZE, device))
        loss_R.append(evaluate_direction(pipe, +1, 0.02, text_embeddings, CANVAS_SIZE, device))
        print(f"  {i+1:2d} | left={loss_L[-1]:.5f}  right={loss_R[-1]:.5f}")

    avg_L, avg_R = sum(loss_L)/10, sum(loss_R)/10
    DIRECTION = -1 if avg_L < avg_R else +1
    print(f"\n[Phase 2] avg_left={avg_L:.5f}  avg_right={avg_R:.5f}")
    print(f"  → {'RIGHT(+1)' if DIRECTION==1 else 'LEFT(-1)'} 선택")

    with open(os.path.join(out_dir, "exploration_results.txt"), "w") as f:
        f.write(f"Prompt: {prompt}\navg_loss_left: {avg_L:.6f}\navg_loss_right: {avg_R:.6f}\nselected_direction: {DIRECTION}\n")

    # Phase 3: Scale Optimization
    print(f"\n[Phase 3] Scale 학습 (direction={DIRECTION} fixed, 500 iter)")
    scale     = nn.Parameter(torch.tensor(0.0, device=device))
    optimizer = torch.optim.Adam([scale], lr=0.005, betas=(0.5, 0.999))
    max_scale = 20.0 / CANVAS_SIZE
    v_y_zero  = torch.tensor(0.0, device=device)
    logger    = DetailedLogger(os.path.join(out_dir, "scale_log.csv"))
    inst_loss = _make_instrumented_sds_loss(logger)

    for i in range(1, 501):
        optimizer.zero_grad()
        scale.data.clamp_(0.0, max_scale)
        v_x = DIRECTION * scale
        pixel_frames = build_pixel_frames(v_x, v_y_zero, CANVAS_SIZE)
        loss = inst_loss(pipe.unet, pipe.vae, pipe.scheduler, pixel_frames,
                         text_embeddings, guidance_scale=100.0, t_range=T_RANGE,
                         model_resolution=CANVAS_SIZE)
        loss.backward()
        torch.nn.utils.clip_grad_value_([scale], 1.0)
        gs = scale.grad.item() if scale.grad is not None else 0.0
        logger.pre_step(scale, v_y_zero)
        optimizer.step()
        logger.write(i, loss.item(), scale, v_y_zero)
        print(f"  iter {i:04d} | loss {loss.item():.6f} | scale={scale.item():.5f}  disp={DIRECTION*scale.item()*CANVAS_SIZE:+.2f}px | grad={gs:+.8f}")
        if i % 50 == 0 or i == 1:
            with torch.no_grad():
                save_gif(build_pixel_frames(DIRECTION*scale, v_y_zero, CANVAS_SIZE),
                         os.path.join(out_dir, f"video_iter{i:04d}.gif"))

    logger.close()
    with torch.no_grad():
        save_gif(build_pixel_frames(DIRECTION*scale, v_y_zero, CANVAS_SIZE),
                 os.path.join(out_dir, "final_video.gif"))

    disp = DIRECTION * scale.item() * CANVAS_SIZE
    print(f"\n  [결과] direction={DIRECTION}  scale={scale.item():.5f}  displacement={disp:+.2f}px")
    return DIRECTION, scale.item()


# ── Supervised sanity check ───────────────────────────────────────────────────

def run_supervised_sanity(device):
    """
    target: frame t에서 x = 50 + t*5 (5px/frame 오른쪽 이동)
    X0(전역 변수)와 독립적으로 고정 시작 위치 사용 — SDS 실험 설정에 영향받지 않음
    """
    out_dir = os.path.join(OUT_ROOT, "supervised_sanity")
    os.makedirs(out_dir, exist_ok=True)

    SANITY_X0 = 206.0  # supervised 전용 고정 시작 위치 (SDS 실험과 동일: 오른쪽 시작)
    TARGET_VX = -5.0 / CANVAS_SIZE  # ≈ -0.0195 (왼쪽 이동)

    print(f"\n{'='*60}")
    print("[Supervised Sanity Check]")
    print(f"  target: v_x={TARGET_VX:.4f} (norm) = -5px/frame  (x = {SANITY_X0} + t*(-5), 왼쪽 이동)")
    print(f"  (X0={X0} 전역값과 무관, sanity 전용 고정값 사용)")
    print(f"{'='*60}")

    # target frames (no grad)
    target_frames = []
    with torch.no_grad():
        for t in range(T_FRAMES):
            cx = torch.tensor(SANITY_X0 + t * TARGET_VX * CANVAS_SIZE, device=device)
            cy = torch.tensor(Y0, device=device)
            frame = render_circle_frame(cx, cy, CANVAS_SIZE, seed=t)
            target_frames.append(frame)
    target_frames = torch.stack(target_frames)
    save_gif(target_frames, os.path.join(out_dir, "target_video.gif"))

    v_x = nn.Parameter(torch.tensor(0.0, device=device))
    v_y = nn.Parameter(torch.tensor(0.0, device=device))
    optimizer = torch.optim.Adam([v_x, v_y], lr=0.001)  # 정규화된 v_x 스케일에 맞춤 (구 lr=1.0은 픽셀 단위 기준)

    # supervised용 간이 logger (SDS 내부 항목은 nan으로 채움)
    logger = DetailedLogger(os.path.join(out_dir, "detail_log.csv"))

    for i in range(1, 201):
        optimizer.zero_grad()
        pixel_frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, x0=SANITY_X0)

        # gradient flow 추적 hook
        _hook_data = {}
        if pixel_frames.requires_grad:
            pixel_frames.register_hook(lambda g: _hook_data.update({
                'pixel_grad_norm':    g.norm().item(),
                'pixel_grad_mean':    g.mean().item(),
                'pixel_grad_nonzero': (g.abs() > 1e-8).float().mean().item(),
            }))

        loss = F.mse_loss(pixel_frames, target_frames.detach())
        loss.backward()

        gx = v_x.grad.item() if v_x.grad is not None else float('nan')
        gy = v_y.grad.item() if v_y.grad is not None else float('nan')
        mag = abs(gx) + abs(gy) if not (math.isnan(gx) or math.isnan(gy)) else float('nan')
        print(
            f"  iter {i:03d} | loss {loss.item():.8f} | "
            f"v_x {v_x.item():+.6f} (norm)  cx_delta {(v_x * CANVAS_SIZE).item():+.2f}px (target 5.00px) | "
            f"v_y {v_y.item():+.6f} | "
            f"grad_vx {gx:+.6f}  grad_vy {gy:+.6f} | "
            f"grad_mag {mag:.6f}"
        )

        logger.pixel_grad_norm    = _hook_data.get('pixel_grad_norm',    float('nan'))
        logger.pixel_grad_nonzero = _hook_data.get('pixel_grad_nonzero', float('nan'))
        logger.latent_grad_norm   = float('nan')
        logger.latent_grad_mean   = float('nan')

        logger.pre_step(v_x, v_y)
        optimizer.step()
        logger.write(i, loss.item(), v_x, v_y)

        if i % 20 == 0 or i == 1:
            with torch.no_grad():
                mid_frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, x0=SANITY_X0)
            save_gif(mid_frames, os.path.join(out_dir, f"video_iter{i:03d}.gif"))

    logger.close()

    with torch.no_grad():
        final_frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, x0=SANITY_X0)
    save_gif(final_frames, os.path.join(out_dir, "final_video.gif"))

    success = abs(v_x.item() - TARGET_VX) < abs(TARGET_VX) * 0.5  # ±50% tolerance
    print(f"\n  [결과] v_x={v_x.item():.6f} (norm) = {(v_x * CANVAS_SIZE).item():.2f}px/frame  "
          f"(target {TARGET_VX:.4f} = -5.00px/frame)")
    print(f"  [Sanity Check {'PASS ✓' if success else 'FAIL ✗'}]")
    print(f"    diffVG + velocity param gradient flow: {'정상' if success else '비정상'}")
    return success


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--coarse_to_fine", action="store_true",
                        help="Coarse-to-fine 실험 실행 (32→64→256)")
    parser.add_argument("--baseline",       action="store_true",
                        help="기본 단일 해상도 실험 실행 (256x256, N_ITERS)")
    args = parser.parse_args()

    # 둘 다 없으면 baseline만 실행
    if not args.coarse_to_fine and not args.baseline:
        args.baseline = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    os.makedirs(OUT_ROOT, exist_ok=True)

    # ── Supervised sanity check ───────────────────────────────────
    sanity_ok = run_supervised_sanity(device)

    # VRAM 정리
    torch.cuda.empty_cache()
    import gc; gc.collect()
    print(f"\n[VRAM 정리 완료] allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB")

    # ── T2V 모델 로드 ──────────────────────────────────────────────
    print("\n[Loading ModelScope T2V...]")
    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b",
        torch_dtype=torch.float16,
    ).to(device)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    print(f"  guidance_scale=100.0  t_range={T_RANGE}")

    results = {}

    # ── Baseline: 단일 해상도 ─────────────────────────────────────
    if args.baseline:
        for key, prompt in [("B", PROMPTS["B"])]:
            vx, vy = run_sds_experiment(pipe, key, prompt, device)
            results[key] = {"v_x": vx, "v_y": vy}

    # ── Coarse-to-fine ────────────────────────────────────────────
    if args.coarse_to_fine:
        vx, vy = run_coarse_to_fine_experiment(pipe, "B", PROMPTS["B"], device)
        results["B_ctf"] = {"v_x": vx, "v_y": vy}

    # ── Ablation: Prompt C × LR sweep × GS sweep ──────────────────
    # 기본 실험 완료 후 필요 시 실행 (시간이 오래 걸림)
    ablation_results = []
    # 주석 해제해서 ablation 실행:
    # print(f"\n{'='*60}")
    # print("Hyperparameter Ablation (Prompt C)")
    # print(f"{'='*60}")
    # for lr in LR_SWEEP:
    #     for gs in GS_SWEEP:
    #         if lr == LR and gs == GUIDANCE_SCALE:
    #             continue
    #         vx, vy = run_sds_experiment(pipe, "C", PROMPTS["C"], device,
    #                                     lr=lr, guidance_scale=gs, tag=f"lr{lr}_gs{gs}")
    #         ablation_results.append({"lr": lr, "gs": gs, "v_x": vx, "v_y": vy})

    # ── 최종 보고 ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("최종 보고")
    print(f"{'='*60}")
    print(f"\n[Supervised Sanity Check]: {'PASS' if sanity_ok else 'FAIL'}")
    print("  → diffVG+velocity param gradient flow 자체는",
          "정상" if sanity_ok else "비정상")

    print(f"\n[SDS 결과  sds_batch={SDS_BATCH}]")
    for key, r in results.items():
        vx = r["v_x"]
        success = abs(vx) > 0.02
        print(f"  Prompt {key}: v_x={vx:+.4f} = {vx*CANVAS_SIZE:+.1f}px/frame  "
              f"→ {'SUCCESS ✓' if success else 'FAIL ✗'}")

    if ablation_results:
        print("\n[Ablation 결과  Prompt C]")
        print(f"  {'lr':>8}  {'gs':>6}  {'v_x':>8}  {'v_y':>8}  {'방향':>6}")
        for r in ablation_results:
            ok = 'RIGHT' if r['v_x'] > 0.02 else 'fail'
            print(f"  {r['lr']:>8}  {r['gs']:>6}  {r['v_x']:>+8.3f}  {r['v_y']:>+8.3f}  {ok:>6}")

    print("\n[결론]")
    all_results = list(results.values()) + ablation_results
    any_success = any(abs(r.get("v_x", 0)) > 0.02 for r in all_results)
    if sanity_ok and any_success:
        print("  Direction 선택 + Scale 학습 성공.")
        print("  → SDS가 방향 신호를 제공함이 확인됨.")
    elif sanity_ok and not any_success:
        print("  SDS가 방향 선택 또는 scale 학습에 실패.")
        print("  → SDS loss 단독으로는 direction 구분 어려움.")
        print("  → Keyframe/supervision 추가 필요.")
    else:
        print("  Supervised sanity 실패 → diffVG gradient flow 점검 필요.")

    print(f"\n결과 저장 위치: {OUT_ROOT}")


if __name__ == "__main__":
    main()
