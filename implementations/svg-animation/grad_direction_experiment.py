"""
grad_direction_experiment.py

SDS gradient direction consistency 측정 실험.
- Prompt: "a ball rolling from left to right"
- v_x만 학습 (v_y=0 고정), 초기값 v_x=0
- 매 iter: grad, sign, v_x, loss 기록
- 분석: 양/음 비율, SNR, rolling mean, 시각화

출력: outputs/grad_direction_<timestamp>/
  gradient_direction_log.csv
  gradient_analysis.png
"""

import os
import sys
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke/diffvg/build/lib.linux-x86_64-cpython-310')

import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from diffusers import DiffusionPipeline
from datetime import datetime as _dt

from ball_sds_experiment import (
    build_pixel_frames,
    save_gif,
    CANVAS_SIZE, T_FRAMES, X0, Y0, RADIUS, T_RANGE,
)

# ── Config ────────────────────────────────────────────────────────────────────
LR          = 0.001
N_ITERS     = 500
CFG_SCALE   = 15.0
T_LOW       = int(T_RANGE[0] * 1000)
T_HIGH      = int(T_RANGE[1] * 1000)

PROMPT_POS  = "a ball rolling from left to right"
PROMPT_UNC  = ""

OUT_ROOT = f"/mnt/8TB_1/JIU/projects/svg_smoke/outputs/grad_direction_{_dt.now().strftime('%m%d_%H%M')}"


# ── Text embedding ─────────────────────────────────────────────────────────────

def encode_text(pipe, prompt, device):
    tokens = pipe.tokenizer(
        [prompt],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        return pipe.text_encoder(tokens.input_ids.to(device))[0]


# ── SDS loss (standard, no NFSD) ──────────────────────────────────────────────

def sds_loss(unet, vae, scheduler, pixel_frames, cond_emb, uncond_emb, device):
    dtype = next(unet.parameters()).dtype

    frames_norm = pixel_frames * 2.0 - 1.0
    latents = vae.encode(frames_norm.to(dtype=dtype)).latent_dist.mean
    latents = latents * vae.config.scaling_factor
    latents = latents.permute(1, 0, 2, 3).unsqueeze(0)  # (1,C,T,h,w)

    t     = torch.randint(T_LOW, T_HIGH, (1,), device=device)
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

        noise_pred = noise_pred_uncond + CFG_SCALE * (noise_pred_cond - noise_pred_uncond)

    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    w_t = (1.0 - alphas_cumprod[t]).view(1, 1, 1, 1, 1)

    target = (latents - w_t * (noise_pred - noise)).detach()
    return F.mse_loss(latents.float(), target.float(), reduction='mean'), t.item()


# ── Analysis & plot ────────────────────────────────────────────────────────────

def analyze_and_plot(csv_path, out_dir):
    iters, v_xs, grads, signs, losses, timesteps = [], [], [], [], [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            iters.append(int(row['iter']))
            v_xs.append(float(row['v_x']))
            grads.append(float(row['grad']))
            signs.append(float(row['grad_sign']))
            losses.append(float(row['loss']))
            timesteps.append(int(row['timestep']))

    grads     = np.array(grads)
    signs     = np.array(signs)
    v_xs      = np.array(v_xs)
    losses    = np.array(losses)
    timesteps = np.array(timesteps)

    pos_ratio = (signs > 0).mean()
    neg_ratio = (signs < 0).mean()
    g_mean    = grads.mean()
    g_std     = grads.std()
    snr       = abs(g_mean / (g_std + 1e-8))

    print("\n" + "="*50)
    print(f"[분석] prompt: {PROMPT_POS}")
    print(f"  Positive grad: {pos_ratio:.2%}  Negative: {neg_ratio:.2%}")
    print(f"  Grad mean: {g_mean:.6f}  std: {g_std:.6f}")
    print(f"  SNR (|mean|/std): {snr:.4f}")
    print(f"  최종 v_x: {v_xs[-1]:+.6f}")
    print(f"  평균 timestep: {timesteps.mean():.1f}  (범위: {timesteps.min()}~{timesteps.max()})")
    # high-t vs low-t 구간별 gradient sign 비율
    med_t = np.median(timesteps)
    hi_mask = timesteps >= med_t
    lo_mask = ~hi_mask
    print(f"  t >= {med_t:.0f} (high noise) neg_ratio: {(signs[hi_mask] < 0).mean():.2%}")
    print(f"  t <  {med_t:.0f} (low  noise) neg_ratio: {(signs[lo_mask] < 0).mean():.2%}")
    if neg_ratio > 0.6:
        if snr < 1.0:
            print("  → Case 1: 방향은 맞으나 variance 과대 (Variance reduction 필요)")
        else:
            print("  → 정상: 방향 맞고 SNR 양호")
    else:
        print("  → Case 2: 평균 방향 자체가 틀림 (keyframe prior 필요)")
    print("="*50)

    # rolling mean (window=10)
    ma10 = np.convolve(signs, np.ones(10)/10, mode='valid')
    ma10_x = np.arange(9, len(signs))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].plot(iters, v_xs)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_ylabel('v_x')
    axes[0].set_title('Parameter Evolution')

    axes[1].scatter(iters, signs, alpha=0.3, s=10, label='raw sign')
    axes[1].plot(ma10_x, ma10, color='red', linewidth=2, label='10-iter MA')
    axes[1].axhline(y=0, color='k', linestyle='--')
    axes[1].set_ylabel('Gradient Sign')
    axes[1].set_title(f'Gradient Direction  (pos={pos_ratio:.1%}, neg={neg_ratio:.1%}, SNR={snr:.3f})')
    axes[1].legend()

    axes[2].plot(iters, losses)
    axes[2].set_ylabel('SDS Loss')
    axes[2].set_xlabel('Iteration')
    axes[2].set_title('Loss')

    plt.tight_layout()
    path = os.path.join(out_dir, 'gradient_analysis.png')
    plt.savefig(path, dpi=150)
    print(f"  시각화 저장: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    print("\n[Loading ModelScope T2V...]")
    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b",
        torch_dtype=torch.float16,
    ).to(device)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)

    os.makedirs(OUT_ROOT, exist_ok=True)

    cond_emb  = encode_text(pipe, PROMPT_POS, device)
    uncond_emb = encode_text(pipe, PROMPT_UNC, device)
    print(f"  text embeddings 완료")
    print(f"  prompt: {PROMPT_POS}")
    print(f"  cfg={CFG_SCALE}  lr={LR}  n_iters={N_ITERS}")

    v_x = nn.Parameter(torch.tensor(0.0, device=device))
    v_y = torch.tensor(0.0, device=device)
    optimizer = torch.optim.Adam([v_x], lr=LR, betas=(0.9, 0.999))

    csv_path = os.path.join(OUT_ROOT, 'gradient_direction_log.csv')
    csv_file = open(csv_path, 'w', newline='', buffering=1)
    writer = csv.DictWriter(csv_file, fieldnames=[
        'iter', 'v_x', 'grad', 'grad_sign', 'loss', 'timestep'
    ])
    writer.writeheader()

    for i in range(1, N_ITERS + 1):
        optimizer.zero_grad()

        pixel_frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, check_grad=True)
        loss, t_val = sds_loss(
            pipe.unet, pipe.vae, pipe.scheduler,
            pixel_frames, cond_emb, uncond_emb, device,
        )
        loss.backward()

        # optimizer.step() 전에 기록
        g = v_x.grad.item() if v_x.grad is not None else 0.0
        writer.writerow({
            'iter':      i,
            'v_x':       v_x.item(),
            'grad':      g,
            'grad_sign': int(np.sign(g)),
            'loss':      loss.item(),
            'timestep':  t_val,
        })

        optimizer.step()

        if i % 50 == 0 or i == 1:
            print(f"  iter {i:04d} | loss {loss.item():.6f} | v_x {v_x.item():+.6f} | grad {g:+.8f} ({'+'if g>0 else'-'})")

    csv_file.close()

    with torch.no_grad():
        save_gif(build_pixel_frames(v_x, v_y, CANVAS_SIZE),
                 os.path.join(OUT_ROOT, 'final_video.gif'))

    analyze_and_plot(csv_path, OUT_ROOT)
    print(f"\n결과 저장: {OUT_ROOT}")


if __name__ == "__main__":
    main()
