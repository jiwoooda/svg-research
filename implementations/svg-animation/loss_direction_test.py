"""
loss_direction_test.py

SDS loss가 올바른 motion direction을 낮은 값으로 주는지 검증.
- v_x = right(+0.02), left(-0.02), still(0.0)
- 각 100 samples 평균
- prompt 2개: "moving to the right", "rolling from left to right"

출력: 콘솔 + outputs/loss_direction_<timestamp>.csv
"""

import os
import sys
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke/diffvg/build/lib.linux-x86_64-cpython-310')

import csv
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DiffusionPipeline
from datetime import datetime as _dt

from ball_sds_experiment import (
    build_pixel_frames,
    CANVAS_SIZE, T_RANGE,
)

# ── Config ────────────────────────────────────────────────────────────────────
N_SAMPLES   = 100
CFG_SCALE   = 15.0
BALL_RADIUS = 100  # 최대 크기 (기본 20px → 100px, latent에서 ~12px)
T_LOW      = int(T_RANGE[0] * 1000)
T_HIGH     = int(T_RANGE[1] * 1000)

MOVEMENTS = {
    "right": +0.02,
    "left":  -0.02,
    "still":  0.00,
}

PROMPTS = [
    "a ball moving to the right",
    "a ball rolling from left to right",
]

OUT_CSV = f"/mnt/8TB_1/JIU/projects/svg_smoke/outputs/loss_direction_{_dt.now().strftime('%m%d_%H%M')}.csv"


# ── Helpers ───────────────────────────────────────────────────────────────────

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


def sds_loss(unet, vae, scheduler, pixel_frames, cond_emb, uncond_emb, device, cfg_scale):
    dtype = next(unet.parameters()).dtype

    frames_norm = pixel_frames * 2.0 - 1.0
    latents = vae.encode(frames_norm.to(dtype=dtype)).latent_dist.mean
    latents = latents * vae.config.scaling_factor
    latents = latents.permute(1, 0, 2, 3).unsqueeze(0)

    t     = torch.randint(T_LOW, T_HIGH, (1,), device=device)
    noise = torch.randn_like(latents)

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
    return F.mse_loss(latents.float(), target.float(), reduction='mean').item()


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

    for prompt in PROMPTS:
        print(f"\n{'='*60}")
        print(f"prompt: {prompt}")
        print(f"{'='*60}")
        cond_emb   = encode_text(pipe, prompt, device)
        uncond_emb = encode_text(pipe, "",     device)

        for name, v_x_val in MOVEMENTS.items():
            v_x = torch.tensor(v_x_val, device=device)
            v_y = torch.tensor(0.0,     device=device)

            losses = []
            with torch.no_grad():
                for s in range(N_SAMPLES):
                    frames = build_pixel_frames(v_x, v_y, CANVAS_SIZE, radius=BALL_RADIUS)
                    loss = sds_loss(
                        pipe.unet, pipe.vae, pipe.scheduler,
                        frames, cond_emb, uncond_emb, device, CFG_SCALE,
                    )
                    losses.append(loss)
                    if (s + 1) % 25 == 0:
                        print(f"  {name:>5} [{s+1:3d}/{N_SAMPLES}] running mean: {np.mean(losses):.6f}")

            mean_l = float(np.mean(losses))
            std_l  = float(np.std(losses))
            results[(prompt, name)] = (mean_l, std_l)
            print(f"  {name:>5}: {mean_l:.6f} ± {std_l:.6f}")

    # ── 판정 ──────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("판정")
    print("="*60)
    for prompt in PROMPTS:
        r_mean, r_std = results[(prompt, "right")]
        l_mean, l_std = results[(prompt, "left")]
        s_mean, s_std = results[(prompt, "still")]
        print(f"\n[{prompt}]")
        print(f"  right: {r_mean:.6f} ± {r_std:.6f}")
        print(f"  left:  {l_mean:.6f} ± {l_std:.6f}")
        print(f"  still: {s_mean:.6f} ± {s_std:.6f}")
        if r_mean < l_mean and r_mean < s_mean:
            print("  → ✓ 오른쪽이 가장 낮음 (SDS 정상)")
        elif l_mean < r_mean:
            print("  → ✗ 왼쪽이 더 낮음 (SDS 방향 반전!)")
        else:
            print("  → ✗ 구분 못 함 (SDS 방향 신호 없음)")

        # t-test 수준의 간단한 significance check
        diff = r_mean - l_mean
        pooled_std = (r_std + l_std) / 2
        snr = abs(diff) / (pooled_std + 1e-8)
        print(f"  (right - left): {diff:+.6f}  SNR: {snr:.3f}")
        if diff < 0:
            print(f"    → 오른쪽이 {abs(diff):.6f} 더 낮음")
        else:
            print(f"    → 왼쪽이 {diff:.6f} 더 낮음")

    # ── CSV 저장 ───────────────────────────────────────────────────────────────
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['prompt', 'movement', 'mean_loss', 'std_loss'])
        w.writeheader()
        for (prompt, name), (mean_l, std_l) in results.items():
            w.writerow({'prompt': prompt, 'movement': name,
                        'mean_loss': mean_l, 'std_loss': std_l})
    print(f"\n결과 저장: {OUT_CSV}")


if __name__ == "__main__":
    main()
