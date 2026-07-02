"""
nfsd_experiment.py

NFSD (Noise-Free Score Distillation) 실험.
SDS의 high-variance noise 문제를 negative prompt로 보완.

gradient = w(t) * (δ_D + s * δ_C)
  δ_D = uncond - neg   (t >= 200)  or  uncond (t < 200)
  δ_C = cond - uncond

결과: outputs/nfsd_<timestamp>/
"""

import os
import sys
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke/diffvg/build/lib.linux-x86_64-cpython-310')

import argparse
import csv
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pydiffvg
import imageio
from diffusers import DiffusionPipeline
from datetime import datetime as _dt

# ── 공유 유틸 임포트 ──────────────────────────────────────────────────────────
from ball_sds_experiment import (
    build_pixel_frames,
    render_circle_frame,
    save_gif,
    CANVAS_SIZE, T_FRAMES, X0, Y0, RADIUS, T_RANGE,
)

# ── Config ────────────────────────────────────────────────────────────────────
LR           = 0.001
N_ITERS      = 500
LOG_INTERVAL = 50
CFG_SCALE    = 15
NEG_T_THRESH = 200
GRAD_ACCUM_K = 1
BALL_RADIUS  = 100  # radius=100 (loss_direction_test에서 방향 신호 확인)

PROMPT_POS = "a ball moving to the right"
PROMPT_NEG = (
    "unrealistic, blurry, low quality, out of focus, ugly, "
    "low contrast, dull, dark, low-resolution, gloomy"
)
PROMPT_UNC = ""

OUT_ROOT = f"/mnt/8TB_1/JIU/projects/svg_smoke/outputs/nfsd_{_dt.now().strftime('%m%d_%H%M')}"


# ── Text embedding ─────────────────────────────────────────────────────────────

def encode_text(pipe, prompt: str, device) -> torch.Tensor:
    tokens = pipe.tokenizer(
        [prompt],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        emb = pipe.text_encoder(tokens.input_ids.to(device))[0]
    return emb  # (1, 77, 768)


# ── NFSD loss ─────────────────────────────────────────────────────────────────

def nfsd_loss_single(unet, vae, scheduler,
                     pixel_frames, cond_emb, uncond_emb, neg_emb,
                     cfg_scale, t_range, neg_t_thresh, device):
    """
    단일 (t, ε) 샘플로 NFSD loss 계산.
    반환: loss (scalar), log_dict
    """
    dtype     = next(unet.parameters()).dtype
    num_steps = scheduler.config.num_train_timesteps
    t_low     = int(t_range[0] * num_steps)
    t_high    = int(t_range[1] * num_steps)

    frames_norm = pixel_frames * 2.0 - 1.0
    latents = vae.encode(frames_norm.to(dtype=dtype)).latent_dist.mean
    latents = latents * vae.config.scaling_factor
    latents = latents.permute(1, 0, 2, 3).unsqueeze(0)  # (1,C,T,h,w)

    t     = torch.randint(t_low, t_high, (1,), device=device)
    noise = torch.randn_like(latents)

    with torch.no_grad():
        latents_noisy = scheduler.add_noise(latents, noise, t)

        noise_pred_uncond = unet(
            latents_noisy, t,
            encoder_hidden_states=uncond_emb,
        ).sample

        noise_pred_cond = unet(
            latents_noisy, t,
            encoder_hidden_states=cond_emb,
        ).sample

        use_neg = t.item() >= neg_t_thresh
        if use_neg:
            noise_pred_neg = unet(
                latents_noisy, t,
                encoder_hidden_states=neg_emb,
            ).sample
            delta_D = noise_pred_uncond - noise_pred_neg
        else:
            delta_D = noise_pred_uncond

        delta_C = noise_pred_cond - noise_pred_uncond

    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    w_t = (1.0 - alphas_cumprod[t]).view(1, 1, 1, 1, 1)

    grad_mean = w_t * (delta_D + cfg_scale * delta_C)

    target = (latents - grad_mean).detach()
    loss   = F.mse_loss(latents.float(), target.float(), reduction='mean')

    log = {
        'timestep':    t.item(),
        'used_neg':    int(use_neg),
        'delta_D_norm': delta_D.norm().item(),
        'delta_C_norm': delta_C.norm().item(),
        'w_t':         w_t.item(),
    }
    return loss, log


# ── Main experiment ────────────────────────────────────────────────────────────

def run_nfsd(pipe, device, grad_accum_k=GRAD_ACCUM_K):
    os.makedirs(OUT_ROOT, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[NFSD] prompt: {PROMPT_POS}")
    print(f"  cfg_scale={CFG_SCALE}  lr={LR}  n_iters={N_ITERS}")
    print(f"  grad_accum_k={grad_accum_k}  neg_t_thresh={NEG_T_THRESH}")
    print(f"  t_range={T_RANGE}  canvas={CANVAS_SIZE}")
    print(f"{'='*60}")

    # text embeddings (초기화 시 1회)
    cond_emb  = encode_text(pipe, PROMPT_POS, device)
    uncond_emb = encode_text(pipe, PROMPT_UNC, device)
    neg_emb    = encode_text(pipe, PROMPT_NEG, device)
    print("  text embeddings 완료 (cond / uncond / neg)")

    v_x = nn.Parameter(torch.tensor(0.005, device=device))
    v_y = torch.tensor(0.0, device=device)
    optimizer = torch.optim.Adam([v_x], lr=LR, betas=(0.5, 0.999))
    max_v = 20.0 / CANVAS_SIZE  # ≈ 0.078

    # initial video
    with torch.no_grad():
        save_gif(
            build_pixel_frames(v_x, v_y, CANVAS_SIZE),
            os.path.join(OUT_ROOT, "initial_video.gif")
        )

    # CSV logger
    csv_path = os.path.join(OUT_ROOT, "detail_log.csv")
    csv_file = open(csv_path, "w", newline="", buffering=1)
    writer   = csv.DictWriter(csv_file, fieldnames=[
        'iter', 'loss', 'v_x', 'grad_vx', 'adam_m1',
        'timestep', 'used_neg', 'delta_D_norm', 'delta_C_norm', 'w_t',
    ])
    writer.writeheader()

    for i in range(1, N_ITERS + 1):
        optimizer.zero_grad()

        loss_sum  = 0.0
        logs_accum = []

        # K번 독립 backward → grad 평균
        for _ in range(GRAD_ACCUM_K):
            pixel_frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, check_grad=True, radius=BALL_RADIUS)
            loss_k, log_k = nfsd_loss_single(
                pipe.unet, pipe.vae, pipe.scheduler,
                pixel_frames, cond_emb, uncond_emb, neg_emb,
                CFG_SCALE, T_RANGE, NEG_T_THRESH, device,
            )
            (loss_k / GRAD_ACCUM_K).backward()
            loss_sum += loss_k.item()
            logs_accum.append(log_k)

        loss_avg = loss_sum / GRAD_ACCUM_K

        torch.nn.utils.clip_grad_value_([v_x], 1.0)

        gx = v_x.grad.item() if v_x.grad is not None else 0.0
        optimizer.step()
        adam_m1 = optimizer.state[v_x]['exp_avg'].item() if v_x in optimizer.state else 0.0

        with torch.no_grad():
            v_x.clamp_(-max_v, max_v)

        # 로그 (K개 평균)
        avg_log = {k: sum(l[k] for l in logs_accum) / grad_accum_k
                   for k in logs_accum[0]}
        avg_log['used_neg'] = int(any(l['used_neg'] for l in logs_accum))

        writer.writerow({
            'iter': i, 'loss': loss_avg,
            'v_x': v_x.item(), 'grad_vx': gx, 'adam_m1': adam_m1,
            'timestep': round(avg_log['timestep']),
            'used_neg': avg_log['used_neg'],
            'delta_D_norm': avg_log['delta_D_norm'],
            'delta_C_norm': avg_log['delta_C_norm'],
            'w_t': avg_log['w_t'],
        })

        sgx = '+' if gx > 0 else '-'
        neg_tag = '[NEG]' if avg_log['used_neg'] else '     '
        print(
            f"  iter {i:04d} {neg_tag} | loss {loss_avg:.6f} | "
            f"v_x {v_x.item():+.6f}  cx_delta {(v_x*CANVAS_SIZE).item():+.2f}px | "
            f"grad {gx:+.8f}({sgx})  adam_m1 {adam_m1:+.8f} | "
            f"δD {avg_log['delta_D_norm']:.3f}  δC {avg_log['delta_C_norm']:.3f}"
        )

        if i % LOG_INTERVAL == 0 or i == 1:
            with torch.no_grad():
                save_gif(build_pixel_frames(v_x, v_y, CANVAS_SIZE, radius=BALL_RADIUS),
                         os.path.join(OUT_ROOT, f"video_iter{i:04d}.gif"))

    csv_file.close()

    with torch.no_grad():
        save_gif(build_pixel_frames(v_x, v_y, CANVAS_SIZE, radius=BALL_RADIUS),
                 os.path.join(OUT_ROOT, "final_video.gif"))

    print(f"\n{'='*60}")
    print(f"[결과] v_x={v_x.item():.6f} = {(v_x*CANVAS_SIZE).item():+.2f}px/frame")
    success = v_x.item() > 0.02  # 오른쪽 방향 & 크기 기준
    print(f"  판정: {'SUCCESS ✓' if success else 'FAIL ✗'}  (v_x > 0.02 기준)")
    print(f"  결과 저장: {OUT_ROOT}")
    print(f"{'='*60}")
    return v_x.item()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=1, help="Multi-sample gradient count (K=3 추천)")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    print("\n[Loading ModelScope T2V...]")
    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b",
        torch_dtype=torch.float16,
    ).to(device)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)

    run_nfsd(pipe, device, grad_accum_k=args.K)


if __name__ == "__main__":
    main()
