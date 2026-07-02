"""
grad_direction_nfsd_compare.py

NFSD gradient direction consistency 비교 실험.
5가지 config를 순차 실행해 SNR, pos/neg ratio, 최종 v_x를 비교.

Config:
  baseline      : neg="",             cfg=7.5
  nfsd_quality  : neg=quality,        cfg=15.0
  nfsd_motion   : neg=motion artifact,cfg=15.0
  nfsd_semantic : neg="no right-to-left movement", cfg=15.0
  cfg15_only    : neg="",             cfg=15.0

출력:
  outputs/nfsd_compare_<name>_<timestamp>/
    gradient_log.csv
    gradient_analysis.png
    final_video.gif
  outputs/nfsd_comparison_<timestamp>.csv  (통합 비교표)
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
    CANVAS_SIZE, T_FRAMES, T_RANGE,
)

# ── Config 정의 ────────────────────────────────────────────────────────────────
LR      = 0.001
N_ITERS = 500
T_LOW   = int(T_RANGE[0] * 1000)
T_HIGH  = int(T_RANGE[1] * 1000)

PROMPT_POS = "a ball moving to the right"

CONFIGS = [
    {
        "name": "baseline",
        "prompt_neg": "",
        "cfg_scale": 7.5,
    },
    {
        "name": "nfsd_quality",
        "prompt_neg": (
            "unrealistic, blurry, low quality, out of focus, ugly, "
            "low contrast, dull, dark, low-resolution, gloomy"
        ),
        "cfg_scale": 15.0,
    },
    {
        "name": "nfsd_motion",
        "prompt_neg": (
            "no sudden direction change, no object deformation, "
            "no inconsistent trajectory, no camera drift, no flicker, "
            "no extra objects, no motion blur"
        ),
        "cfg_scale": 15.0,
    },
    {
        "name": "nfsd_semantic",
        "prompt_neg": "no right-to-left movement",
        "cfg_scale": 15.0,
    },
    {
        "name": "cfg15_only",
        "prompt_neg": "",
        "cfg_scale": 15.0,
    },
]

RUN_TS = _dt.now().strftime('%m%d_%H%M')
OUT_BASE = "/mnt/8TB_1/JIU/projects/svg_smoke/outputs"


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


# ── SDS loss ──────────────────────────────────────────────────────────────────

def sds_loss(unet, vae, scheduler, pixel_frames, cond_emb, uncond_emb, device, cfg_scale):
    dtype = next(unet.parameters()).dtype

    frames_norm = pixel_frames * 2.0 - 1.0
    latents = vae.encode(frames_norm.to(dtype=dtype)).latent_dist.mean
    latents = latents * vae.config.scaling_factor
    latents = latents.permute(1, 0, 2, 3).unsqueeze(0)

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

        noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)

    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    w_t = (1.0 - alphas_cumprod[t]).view(1, 1, 1, 1, 1)

    target = (latents - w_t * (noise_pred - noise)).detach()
    return F.mse_loss(latents.float(), target.float(), reduction='mean'), t.item()


# ── Single experiment ─────────────────────────────────────────────────────────

def run_single_experiment(pipe, cond_emb, uncond_emb, cfg_scale, out_dir):
    device = cond_emb.device

    v_x = nn.Parameter(torch.tensor(0.0, device=device))
    v_y = torch.tensor(0.0, device=device)
    optimizer = torch.optim.Adam([v_x], lr=LR, betas=(0.9, 0.999))

    csv_path = os.path.join(out_dir, 'gradient_log.csv')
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
            pixel_frames, cond_emb, uncond_emb, device, cfg_scale,
        )
        loss.backward()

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
            print(f"    iter {i:04d} | v_x {v_x.item():+.6f} | grad {g:+.8f} | loss {loss.item():.6f}")

    csv_file.close()

    with torch.no_grad():
        save_gif(build_pixel_frames(v_x, v_y, CANVAS_SIZE),
                 os.path.join(out_dir, 'final_video.gif'))

    return csv_path, v_x.item()


# ── Analysis ──────────────────────────────────────────────────────────────────

def analyze_and_plot(csv_path, out_dir, config_name):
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

    med_t   = np.median(timesteps)
    hi_mask = timesteps >= med_t
    lo_mask = ~hi_mask
    hi_neg  = (signs[hi_mask] < 0).mean()
    lo_neg  = (signs[lo_mask] < 0).mean()

    print(f"  Positive: {pos_ratio:.2%}  Negative: {neg_ratio:.2%}")
    print(f"  Grad mean: {g_mean:.6f}  std: {g_std:.6f}  SNR: {snr:.4f}")
    print(f"  평균 timestep: {timesteps.mean():.1f}  "
          f"t>={med_t:.0f} neg%: {hi_neg:.2%}  t<{med_t:.0f} neg%: {lo_neg:.2%}")
    print(f"  최종 v_x: {v_xs[-1]:+.6f}")

    # plot
    ma10   = np.convolve(signs, np.ones(10)/10, mode='valid')
    ma10_x = np.arange(9, len(signs))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle(config_name, fontsize=14)

    axes[0].plot(iters, v_xs)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_ylabel('v_x')
    axes[0].set_title('Parameter Evolution')

    axes[1].scatter(iters, signs, alpha=0.3, s=10, label='raw sign')
    axes[1].plot(ma10_x, ma10, color='red', linewidth=2, label='10-iter MA')
    axes[1].axhline(y=0, color='k', linestyle='--')
    axes[1].set_ylabel('Gradient Sign')
    axes[1].set_title(f'Gradient Direction  pos={pos_ratio:.1%}  neg={neg_ratio:.1%}  SNR={snr:.3f}')
    axes[1].legend()

    axes[2].plot(iters, losses)
    axes[2].set_ylabel('SDS Loss')
    axes[2].set_xlabel('Iteration')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'gradient_analysis.png'), dpi=150)
    plt.close()

    return {
        'pos_ratio': float(pos_ratio),
        'neg_ratio': float(neg_ratio),
        'grad_mean': float(g_mean),
        'grad_std':  float(g_std),
        'snr':       float(snr),
        'final_v_x': float(v_xs[-1]),
        'hi_neg':    float(hi_neg),
        'lo_neg':    float(lo_neg),
    }


# ── Compare ───────────────────────────────────────────────────────────────────

def compare_results(results):
    print("\n" + "="*90)
    print("NFSD 비교 분석 결과")
    print("="*90)
    print(f"{'Config':<20} | {'SNR':>6} | {'Pos%':>5} | {'Neg%':>5} | {'최종 v_x':>10} | {'성공':>4}")
    print("-" * 90)

    baseline_snr = results.get('baseline', {}).get('snr', 1e-8)
    for name, s in results.items():
        # v_x > 0 = 오른쪽 (left to right 정방향)
        moved     = "✓" if s['final_v_x'] > 0.02 else "✗"
        direction = "→" if s['final_v_x'] > 0 else "←"
        print(f"{name:<20} | {s['snr']:>6.3f} | {s['pos_ratio']*100:>5.1f} | "
              f"{s['neg_ratio']*100:>5.1f} | {s['final_v_x']:>+10.6f} | {moved} {direction}")

    print("="*90)
    print(f"\nBaseline SNR: {baseline_snr:.4f}")
    for name, s in results.items():
        if name == 'baseline':
            continue
        imp = s['snr'] / (baseline_snr + 1e-8)
        print(f"  {name:<20}: SNR={s['snr']:.4f}  ({imp:.2f}x vs baseline)")

    # 판정
    print()
    q_snr = results.get('nfsd_quality', {}).get('snr', 0)
    c_snr = results.get('cfg15_only',   {}).get('snr', 0)
    if q_snr > 0.1:
        print("→ Case A: NFSD 효과적 (SNR > 0.1)")
    elif abs(q_snr - c_snr) < 0.01:
        print("→ Case C: CFG만 중요, negative 기여 없음")
    else:
        print("→ Case B: 운빨 (SNR 개선 미미하나 v_x 성공)")

    # CSV 저장
    out_csv = os.path.join(OUT_BASE, f'nfsd_comparison_{RUN_TS}.csv')
    with open(out_csv, 'w', newline='') as f:
        fieldnames = ['config'] + list(next(iter(results.values())).keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for name, s in results.items():
            w.writerow({'config': name, **s})
    print(f"\n비교표 저장: {out_csv}")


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

    results = {}

    for cfg in CONFIGS:
        name = cfg['name']
        print(f"\n{'='*60}")
        print(f"[{name}]  cfg={cfg['cfg_scale']}")
        print(f"  neg: {cfg['prompt_neg'][:60] or '(empty)'}")
        print(f"{'='*60}")

        out_dir = os.path.join(OUT_BASE, f"nfsd_compare_{name}_{RUN_TS}")
        os.makedirs(out_dir, exist_ok=True)

        cond_emb   = encode_text(pipe, PROMPT_POS,        device)
        uncond_emb = encode_text(pipe, cfg['prompt_neg'], device)

        csv_path, _ = run_single_experiment(
            pipe, cond_emb, uncond_emb, cfg['cfg_scale'], out_dir
        )

        stats = analyze_and_plot(csv_path, out_dir, name)
        results[name] = stats

    compare_results(results)


if __name__ == "__main__":
    main()
