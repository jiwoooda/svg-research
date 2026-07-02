import os
import sys
import builtins
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import pydiffvg
import imageio
from diffusers import DiffusionPipeline

from point_mlp import PointMLP, GlobalMLP, extract_base_points, apply_global_local
from sds_loss import sds_loss
from shape_loss import build_triangles, make_faces_tensor, transition_loss_all_frames
from experiments import EXPERIMENTS


# ── Utilities ──────────────────────────────────────────────────────────────────

def get_text_embeddings(pipe, prompt, device):
    tokens = pipe.tokenizer(
        [prompt, ""],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        emb = pipe.text_encoder(tokens.input_ids.to(device))[0]
    return emb.flip(0)


def render_frame(shapes, shape_groups, canvas_size=512, seed=0):
    W = H = canvas_size
    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, shape_groups)
    img = pydiffvg.RenderFunction.apply(W, H, 2, 2, seed, None, *scene_args)
    return img[..., :3].permute(2, 0, 1)


def augment_frames(frames: torch.Tensor) -> torch.Tensor:
    """Random crop + perspective for SDS regularization (Minor #7)."""
    T, C, H, W = frames.shape
    # random crop: 80-100% of size
    scale = torch.empty(1).uniform_(0.80, 1.0).item()
    crop_h, crop_w = int(H * scale), int(W * scale)
    top  = torch.randint(0, H - crop_h + 1, (1,)).item()
    left = torch.randint(0, W - crop_w + 1, (1,)).item()
    frames = frames[:, :, top:top + crop_h, left:left + crop_w]
    frames = F.interpolate(frames, size=(H, W), mode='bilinear', align_corners=False)

    # mild perspective distortion
    start = [[0, 0], [W, 0], [W, H], [0, H]]
    jitter = int(W * 0.04)
    end = [[s[0] + torch.randint(-jitter, jitter + 1, (1,)).item(),
            s[1] + torch.randint(-jitter, jitter + 1, (1,)).item()] for s in start]
    frames = torch.stack([
        TF.perspective(frames[t], start, end) for t in range(T)
    ])
    return frames


def save_gif(frames_tensor, path, fps=8):
    frames_np = (
        frames_tensor.detach().cpu().clamp(0, 1)
        .permute(0, 2, 3, 1).numpy() * 255
    ).astype(np.uint8)
    imageio.mimsave(path, frames_np, fps=fps)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp",       default="smoke", choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--inter_dim", type=int,   default=128)
    parser.add_argument("--lr",        type=float, default=2e-3)
    parser.add_argument("--lr_final",  type=float, default=8e-4)
    parser.add_argument("--n_iters",   type=int,   default=None)
    parser.add_argument("--mask",      action="store_true", help="fixed_paths offset 차단")
    parser.add_argument("--mono_w",    type=float, default=0.0)
    parser.add_argument("--mono_axis", default="ty", choices=["tx", "ty"])
    parser.add_argument("--trans_w",   type=float, default=0.0, help="Transition loss 가중치 (프레임 간 부드러움)")
    parser.add_argument("--sep_frames", action="store_true", help="frame_offsets를 별도 optimizer로 매 iter 업데이트")
    parser.add_argument("--lr_frames", type=float, default=None, help="frame_offsets optimizer lr (기본값: --lr과 동일)")
    parser.add_argument("--tag",       default="", help="실험 구분용 태그 (폴더명에 추가)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = EXPERIMENTS[args.exp](device)
    if args.n_iters is not None:
        cfg.n_iters = args.n_iters

    tags = f"mlp_d{args.inter_dim}"
    if args.mask and cfg.fixed_paths:
        tags += "_masked"
    if args.mono_w > 0:
        tags += f"_mono{args.mono_axis}{args.mono_w}"
    if args.trans_w > 0:
        tags += f"_trans{args.trans_w}"
    if args.sep_frames:
        tags += "_sepfr"
    if args.tag:
        tags += f"_{args.tag}"
    from datetime import datetime
    tags += "_" + datetime.now().strftime("%m%d_%H%M")
    out_dir = f"/mnt/8TB_1/JIU/projects/svg_smoke/outputs/{cfg.name}_{tags}"
    os.makedirs(out_dir, exist_ok=True)

    # ── 로깅 ───────────────────────────────────────────────────────────────────
    _logs_dir = "/mnt/8TB_1/JIU/projects/svg_smoke/outputs/logs"
    os.makedirs(_logs_dir, exist_ok=True)
    _log_f  = open(f"{out_dir}/train.log", "w", buffering=1)
    _log_f2 = open(f"{_logs_dir}/{cfg.name}_{tags}.log", "w", buffering=1)
    _orig_print = builtins.print
    def print(*args, **kwargs):
        kwargs.setdefault("flush", True)
        _orig_print(*args, **kwargs)
        _kw = {k: v for k, v in kwargs.items() if k != "file"}
        _orig_print(*args, file=_log_f,  **_kw)
        _orig_print(*args, file=_log_f2, **_kw)

    # ── base points ────────────────────────────────────────────────────────────
    base_shapes  = cfg.base_shapes
    shape_groups = cfg.shape_groups
    base_points_flat, point_counts = extract_base_points(base_shapes)
    base_points_flat = base_points_flat.to(device)
    total_points = base_points_flat.shape[0]
    N_paths = len(base_shapes)

    print(
        f"[exp={cfg.name}] paths={N_paths} total_points={total_points} "
        f"point_counts={point_counts} T={cfg.T_frames} inter_dim={args.inter_dim}"
    )
    print(f"prompt: {cfg.prompt}")

    # ── Transition용 삼각분할 전처리 (1회) ───────────────────────────────────────
    triangles = build_triangles(base_shapes, point_counts) if (args.trans_w > 0) else []
    faces_tensor = make_faces_tensor(triangles, device) if triangles else None
    if triangles:
        print(f"[shape] triangles={len(triangles)}  trans_w={args.trans_w}")

    # ── MLP 초기화 ─────────────────────────────────────────────────────────────
    local_mlp = PointMLP(
        total_points=total_points,
        num_frames=cfg.T_frames,
        inter_dim=args.inter_dim,
        canvas_size=cfg.canvas_size,
        n_paths=N_paths,
        fixed_paths=cfg.fixed_paths,
    ).to(device)

    global_mlp = GlobalMLP(
        n_paths=N_paths,
        num_frames=cfg.T_frames,
        inter_dim=args.inter_dim,
        point_feat_dim=args.inter_dim,  # matches local_mlp backbone output dim
    ).to(device)

    # fixed_paths mask: 해당 path의 local offset을 0으로 차단
    fixed_mask = None
    if args.mask and cfg.fixed_paths:
        fixed_mask = torch.ones(total_points, 2, device=device)
        cursor = 0
        for i, n_pts in enumerate(point_counts):
            if i in cfg.fixed_paths:
                fixed_mask[cursor:cursor + n_pts] = 0.0
            cursor += n_pts

        # global transform도 fixed_paths는 0으로
        global_mask = torch.ones(N_paths, 7, device=device)
        for i in cfg.fixed_paths:
            global_mask[i] = 0.0
        global_mask = global_mask.unsqueeze(0)  # (1, N_paths, 7)

        print(f"[mask] fixed_paths={cfg.fixed_paths}")
    else:
        global_mask = None


    def get_lr(step):
        t = step / cfg.n_iters
        return args.lr_final + (args.lr - args.lr_final) * (1 - t)

    # optimizer 구성
    if args.sep_frames:
        lr_frames = args.lr_frames if args.lr_frames is not None else args.lr
        opt_frames = torch.optim.Adam([local_mlp.frame_offsets], lr=lr_frames)
        opt_local  = torch.optim.Adam(
            [p for n, p in local_mlp.named_parameters() if n != 'frame_offsets'],
            lr=args.lr,
        )
        print(f"[sep_frames] frame_offsets lr={lr_frames:.5f}, local mlp lr={args.lr:.5f}")
    else:
        opt_frames = None
        opt_local  = torch.optim.Adam(local_mlp.parameters(), lr=args.lr)
    opt_global = torch.optim.Adam(global_mlp.parameters(), lr=args.lr)

    # ── diffusion model ────────────────────────────────────────────────────────
    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16,
    ).to(device)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    text_embeddings = get_text_embeddings(pipe, cfg.prompt, device)

    # ── Training loop ──────────────────────────────────────────────────────────
    for i in range(1, cfg.n_iters + 1):
        lr = get_lr(i)
        for opt in (opt_local, opt_global):
            for pg in opt.param_groups:
                pg["lr"] = lr
        if opt_frames is not None:
            for pg in opt_frames.param_groups:
                pg["lr"] = args.lr_frames if args.lr_frames is not None else lr

        # LiveSketch: 홀수 iter → local, 짝수 iter → global
        optimize_local  = (i % 2 == 1)
        optimize_global = (i % 2 == 0)

        opt_local.zero_grad()
        opt_global.zero_grad()
        if opt_frames is not None:
            opt_frames.zero_grad()

        # NeRF PE: full activation
        nerf_alpha = float(local_mlp.nerf_enc.out_dim // 4)

        # shared backbone: compute point features once, share with GlobalMLP
        point_feats = local_mlp.get_point_feats(base_points_flat, alpha=nerf_alpha)  # (P, D)

        local_offsets = local_mlp(
            base_points_flat, alpha=nerf_alpha, point_feats=point_feats,
            point_counts=point_counts,
        )  # (T, P, 2)

        # per-path backbone: mean pool point features within each path
        path_feats_list, cursor = [], 0
        for n_pts in point_counts:
            path_feats_list.append(point_feats[cursor:cursor + n_pts].mean(0))
            cursor += n_pts
        path_feats = torch.stack(path_feats_list)  # (N_paths, D)

        global_transforms = global_mlp(path_feats)  # (T, N_paths, 7)


        if fixed_mask is not None:
            local_offsets     = local_offsets * fixed_mask.unsqueeze(0)
            global_transforms = global_transforms * global_mask

        frames_shapes = apply_global_local(
            base_shapes, global_transforms, local_offsets, point_counts
        )
        # Transition loss용: global+local이 적용된 전체 frame points (T, P, 2)
        all_points = torch.stack([
            torch.cat([path.points for path in fs], dim=0) for fs in frames_shapes
        ], dim=0)

        pixel_frames = torch.stack([
            render_frame(fs, shape_groups, cfg.canvas_size, seed=t)
            for t, fs in enumerate(frames_shapes)
        ])  # (T, 3, H, W)

        # Augment rendered frames before SDS (Minor #7)
        pixel_aug = augment_frames(pixel_frames)

        # CFG scale: local iter=30, global iter=40 (Critical #4)
        cfg_scale = 30.0 if optimize_local else 40.0

        loss = sds_loss(
            pipe.unet, pipe.vae, pipe.scheduler,
            pixel_aug, text_embeddings,
            guidance_scale=cfg_scale,
            t_range=cfg.t_range,
        )

        # monotonic constraint
        if args.mono_w > 0.0 and cfg.mono_groups:
            axis = 1 if args.mono_axis == "ty" else 0
            cursor, mono_loss = 0, torch.tensor(0.0, device=device)
            for gname, n_pts in zip(
                [cfg.path_to_group[p] for p in range(N_paths)], point_counts
            ):
                if gname in cfg.mono_groups:
                    anchor_off = local_offsets[:, cursor:cursor + n_pts:3, axis].mean(1)
                    if args.mono_axis == "ty":
                        violations = F.relu(anchor_off[1:] - anchor_off[:-1])
                    else:
                        violations = F.relu(anchor_off[:-1] - anchor_off[1:])
                    mono_loss = mono_loss + violations.pow(2).mean()
                cursor += n_pts
            loss = loss + args.mono_w * mono_loss

        # Transition loss: 연속 프레임 간 각도 보존 (끊김 방지)
        if args.trans_w > 0.0 and faces_tensor is not None:
            loss = loss + args.trans_w * transition_loss_all_frames(
                all_points, faces_tensor
            )

        loss.backward()

        if opt_frames is not None:
            opt_frames.step()  # frame_offsets 매 iter 업데이트
        if optimize_local:
            opt_local.step()
        if optimize_global:
            opt_global.step()

        if i % 50 == 0:
            with torch.no_grad():
                # fixed 제외한 free paths만 offset 계산
                free_start = sum(point_counts[j] for j in range(N_paths) if j not in (cfg.fixed_paths or []))
                free_mask_idx = []
                cur = 0
                for j, n in enumerate(point_counts):
                    if j not in (cfg.fixed_paths or []):
                        free_mask_idx.extend(range(cur, cur + n))
                    cur += n
                if free_mask_idx:
                    l_mag = local_offsets[:, free_mask_idx, :].abs().mean().item()
                else:
                    l_mag = local_offsets.abs().mean().item()
                g_mag  = global_transforms[..., :2].abs().mean().item()
                tr_val = transition_loss_all_frames(all_points, faces_tensor).item() if faces_tensor is not None else 0.0
                # 프레임 간 변화량 (frame 0 vs frame 15)
                frame_var = (local_offsets[-1] - local_offsets[0]).abs().mean().item()
            print(
                f"iter {i:04d} | loss {loss.item():.4f} | "
                f"local(free)={l_mag:.3f} global_tx/ty={g_mag:.3f} "
                f"frame_var={frame_var:.3f} transition={tr_val:.4f} | lr={lr:.5f}"
            )
            save_gif(pixel_frames, f"{out_dir}/output_iter{i:04d}.gif")

    _log_f.close()
    _log_f2.close()


if __name__ == "__main__":
    main()
