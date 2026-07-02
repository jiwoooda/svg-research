# DiffVG gradient flow 검증 스크립트
#
# 목적: "delta → DiffVG render → MSE(target) → backward" 파이프라인만 테스트.
#       SDS/VAE/UNet/VMC 코드 일절 없음.
#
# 성공 조건:
#   1. loss가 단조 감소
#   2. mobile path의 ty가 [0, -x, -2x, ...] 형태로 수렴
#   3. fixed_delta abs mean이 0.000000 유지 (masking 정상)
#
# 실행 예시:
#   python mse_test.py --exp smoke \
#       --target_gif inference_test/modelscope/smoke.gif --mask
#
#   python mse_test.py --exp campfire \
#       --target_gif inference_test/modelscope/campfire.gif --mask --n_iters 300

import os
import sys
import builtins
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pydiffvg
import imageio

from delta_applicator import apply_delta
from experiments import EXPERIMENTS


# ── Utilities ─────────────────────────────────────────────────────────────────

def render_frame(shapes, shape_groups, canvas_size=512, seed=0):
    """Returns (3, H, W) float32 tensor in [0, 1]."""
    W = H = canvas_size
    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, shape_groups)
    img = pydiffvg.RenderFunction.apply(W, H, 2, 2, seed, None, *scene_args)
    return img[..., :3].permute(2, 0, 1)


def save_gif(frames_tensor, path, fps=8):
    """Save (T, 3, H, W) float32 tensor as GIF."""
    frames_np = (
        frames_tensor.detach().cpu().clamp(0, 1)
        .permute(0, 2, 3, 1).numpy() * 255
    ).astype(np.uint8)
    imageio.mimsave(path, frames_np, fps=fps)


def load_target_gif(path, T_frames, canvas_size, device):
    """GIF → (T, 3, H, W) float32 tensor in [0, 1]."""
    frames_raw = imageio.mimread(path)
    assert len(frames_raw) == T_frames, (
        f"target GIF 프레임 수 {len(frames_raw)} ≠ T_frames {T_frames}"
    )
    frames = []
    for f in frames_raw:
        t = torch.from_numpy(f[..., :3].copy()).float() / 255.0  # (H, W, 3)
        t = t.permute(2, 0, 1).unsqueeze(0)                      # (1, 3, H, W)
        if t.shape[-2] != canvas_size or t.shape[-1] != canvas_size:
            t = F.interpolate(t, (canvas_size, canvas_size),
                              mode='bilinear', align_corners=False)
        frames.append(t.squeeze(0))
    return torch.stack(frames).to(device)                        # (T, 3, H, W)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DiffVG gradient flow 검증 (MSE only)")
    parser.add_argument("--exp",        default="smoke", choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--target_gif", required=True,   help="target GIF 경로 (T_frames 프레임)")
    parser.add_argument("--n_iters",    type=int, default=500)
    parser.add_argument("--lr",         type=float, default=None,
                        help="learning rate (기본값: experiments.py cfg.lr)")
    parser.add_argument("--mask",       action="store_true",
                        help="cfg.fixed_paths gradient 차단")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg    = EXPERIMENTS[args.exp](device)
    lr     = args.lr if args.lr is not None else cfg.lr
    n_iters = args.n_iters

    # ── 출력 디렉토리 & 로그 설정 ─────────────────────
    out_dir  = f'/mnt/8TB_1/JIU/projects/svg_smoke/outputs/mse_test_{cfg.name}'
    logs_dir = '/mnt/8TB_1/JIU/projects/svg_smoke/outputs/logs'
    os.makedirs(out_dir,  exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    log_name = f'mse_test_{cfg.name}.log'
    _log_f   = open(f'{out_dir}/train.log',       'w', buffering=1)
    _log_f2  = open(f'{logs_dir}/{log_name}',     'w', buffering=1)
    _orig_print = builtins.print
    def print(*a, **kw):
        kw.setdefault('flush', True)
        _orig_print(*a, **kw)
        _kw = {k: v for k, v in kw.items() if k != 'file'}
        _orig_print(*a, file=_log_f,  **_kw)
        _orig_print(*a, file=_log_f2, **_kw)

    print(f"[mse_test] exp={cfg.name}  mask={args.mask}  n_iters={n_iters}  lr={lr}")

    # ── target GIF 로드 ───────────────────────────────
    target_frames = load_target_gif(args.target_gif, cfg.T_frames, cfg.canvas_size, device)
    print(f"[mse_test] target: {args.target_gif}  shape={tuple(target_frames.shape)}")

    # ── delta 초기화 ──────────────────────────────────
    N_paths     = len(cfg.base_shapes)
    delta       = nn.Parameter(torch.zeros(N_paths, cfg.T_frames, 4, device=device))
    optimizer   = torch.optim.Adam([delta], lr=lr)

    # ── gradient masking ──────────────────────────────
    mobile_paths = list(range(N_paths))
    if args.mask and cfg.fixed_paths:
        mobile_paths = [i for i in range(N_paths) if i not in cfg.fixed_paths]
        path_mask = torch.ones(N_paths, 1, 1, device=device)
        for p in cfg.fixed_paths:
            path_mask[p] = 0.0
        delta.register_hook(lambda g: g * path_mask)
        print(f"[mask] fixed={cfg.fixed_paths}  mobile={mobile_paths}")

    print(f"{'iter':>6} | {'loss':>10} | {'mobile_delta':>12} | {'fixed_delta':>11} | ty[{mobile_paths[0]}]")
    print("-" * 100)

    # ── Training loop ─────────────────────────────────
    for i in range(1, n_iters + 1):
        optimizer.zero_grad()

        frames_shapes = apply_delta(cfg.base_shapes, delta)
        pixel_frames  = torch.stack([
            render_frame(fs, cfg.shape_groups, cfg.canvas_size, seed=t)
            for t, fs in enumerate(frames_shapes)
        ])

        loss = F.mse_loss(pixel_frames, target_frames)
        loss.backward()
        optimizer.step()

        if i % 50 == 0:
            with torch.no_grad():
                mobile_abs = delta[mobile_paths].abs().mean().item() if mobile_paths else 0.0
                fixed_abs  = delta[cfg.fixed_paths].abs().mean().item() if cfg.fixed_paths else 0.0
                ty_path    = mobile_paths[0]
                ty_vals    = delta[ty_path, :, 1].detach().cpu().tolist()
                ty_str     = " ".join(f"{v:+.1f}" for v in ty_vals)
            print(
                f"iter {i:04d} | loss {loss.item():.6f} | "
                f"mobile_delta {mobile_abs:.6f} | fixed_delta {fixed_abs:.6f} | "
                f"ty[{ty_path}]: [{ty_str}]"
            )

        if i % 100 == 0:
            save_gif(pixel_frames, f"{out_dir}/output_iter{i:04d}.gif")

    _log_f.close()
    _log_f2.close()


if __name__ == "__main__":
    main()
