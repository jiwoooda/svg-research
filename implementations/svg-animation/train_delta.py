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
from diffusers import DiffusionPipeline

from delta_applicator import apply_delta
from sds_loss import sds_loss
from vmc_sds_loss import vmc_loss, TemporalHookManager
from keyframe_delta import KeyframeDelta
from experiments import EXPERIMENTS


# ── Utilities ─────────────────────────────────────────────────────────────────
def get_text_embeddings(pipe, prompt: str, device) -> torch.Tensor:
    """
    Returns (2, 77, 768) tensor: [uncond_embedding, cond_embedding]
    """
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
        embeddings = text_encoder(tokens.input_ids.to(device))[0]
    return embeddings.flip(0)


def render_frame(
    shapes: list,
    shape_groups: list,
    canvas_size: int = 512,
    seed: int = 0,
) -> torch.Tensor:
    """Returns (3, H, W) float32 tensor in [0, 1]."""
    W = H = canvas_size
    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, shape_groups)
    render = pydiffvg.RenderFunction.apply
    img = render(W, H, 2, 2, seed, None, *scene_args)
    return img[..., :3].permute(2, 0, 1)


def save_gif(frames_tensor: torch.Tensor, path: str, fps: int = 8):
    """Save (T, 3, H, W) float32 tensor as GIF."""
    frames_np = (
        frames_tensor.detach().cpu().clamp(0, 1)
        .permute(0, 2, 3, 1).numpy() * 255
    ).astype(np.uint8)
    imageio.mimsave(path, frames_np, fps=fps)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp",
        default="smoke",
        choices=list(EXPERIMENTS.keys()),
        help=f"실험 선택: {list(EXPERIMENTS.keys())}",
    )
    parser.add_argument(
        "--delta_mode",
        default="flat",
        choices=["flat", "hierarchical"],
        help="flat: path별 delta / hierarchical: 그룹+path delta 합산 (keyframe 모드에선 무시)",
    )
    parser.add_argument(
        "--accum",
        action="store_true",
        help="delta를 속도로 해석해 누적합으로 적용 (keyframe 모드에선 무시)",
    )
    parser.add_argument(
        "--smooth_w",
        type=float,
        default=0.0,
        help="프레임 간 속도 변화 페널티 weight (accum 모드에서 유효)",
    )
    parser.add_argument(
        "--delta_init",
        default="zeros",
        choices=["zeros", "random"],
        help="delta 초기값: zeros 또는 random",
    )
    parser.add_argument(
        "--delta_init_scale",
        type=float,
        default=1.0,
        help="random init 시 tx/ty 표준편차 (픽셀 단위)",
    )
    parser.add_argument(
        "--vmc_mode",
        default="off",
        choices=["off", "a1", "a2", "a3"],
        help="VMC loss 모드",
    )
    parser.add_argument(
        "--vmc_lambda",
        type=float,
        default=0.1,
        help="A-2, A-3 보조 loss 가중치",
    )
    parser.add_argument(
        "--mask",
        action="store_true",
        help="cfg.fixed_paths에 지정된 path의 gradient를 차단",
    )
    parser.add_argument(
        "--no_scale",
        action="store_true",
        help="scale channel(ch3) gradient를 0으로 차단 — tx/ty 신호에만 집중",
    )
    parser.add_argument(
        "--n_iters",
        type=int,
        default=None,
        help="학습 iteration 수 (기본값: experiments.py cfg.n_iters)",
    )
    # ── Keyframe 옵션 ──────────────────────────────────
    parser.add_argument(
        "--keyframe",
        action="store_true",
        help="CSS Keyframe 구조 활성화: K개 keyframe → linear interp → T_frames",
    )
    parser.add_argument(
        "--n_keyframes",
        type=int,
        default=4,
        help="keyframe 개수 (기본 4: 0%%, 33%%, 66%%, 100%% 지점)",
    )
    parser.add_argument(
        "--mono_w",
        type=float,
        default=0.0,
        help="keyframe 단조 이동 제약 loss 가중치 (기본 0: 비활성)",
    )
    parser.add_argument(
        "--mono_axis",
        default="ty",
        choices=["tx", "ty"],
        help="단조 제약 축: ty=위로(연기/불꽃), tx=오른쪽(풍선)",
    )
    parser.add_argument(
        "--inspect_unet",
        action="store_true",
        help="UNet 레이어 이름 출력 후 종료",
    )
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── inspect_unet ──────────────────────────────────
    if args.inspect_unet:
        _pipe = DiffusionPipeline.from_pretrained(
            "damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16,
        ).to(device)
        for name, _ in _pipe.unet.named_modules():
            n = name.lower()
            if 'temp' in n or ('attn' in n and 'transformer' in n):
                print(f"  {name}")
        return

    # ── 실험 config 로드 ──────────────────────────────
    cfg = EXPERIMENTS[args.exp](device)
    if args.n_iters is not None:
        cfg.n_iters = args.n_iters

    # ── out_dir 태그 조합 ─────────────────────────────
    if args.keyframe:
        mode_tag = f"kf{args.n_keyframes}"
    else:
        accum_tag = "_accum" if args.accum else ""
        mode_tag  = args.delta_mode + accum_tag

    vmc_tag    = f"_vmc{args.vmc_mode}" if args.vmc_mode != "off" else ""
    init_tag   = f"_init{args.delta_init}" + (f"{args.delta_init_scale}" if args.delta_init == "random" else "")
    iters_tag  = f"_n{cfg.n_iters}" if args.n_iters is not None else ""
    mask_tag   = "_masked" if args.mask and cfg.fixed_paths else ""
    mono_tag   = f"_mono{args.mono_axis}{args.mono_w}" if args.keyframe and args.mono_w > 0.0 else ""
    noscale_tag = "_noscale" if args.no_scale else ""

    out_dir = (
        f'/mnt/8TB_1/JIU/projects/svg_smoke/outputs/'
        f'{cfg.name}_{mode_tag}{init_tag}{iters_tag}{mask_tag}{mono_tag}{noscale_tag}{vmc_tag}'
    )
    os.makedirs(out_dir, exist_ok=True)

    # 로그를 out_dir/train.log + logs/ 두 곳에 동시 기록 (conda run buffering 우회)
    _logs_dir = '/mnt/8TB_1/JIU/projects/svg_smoke/outputs/logs'
    os.makedirs(_logs_dir, exist_ok=True)
    _log_name  = os.path.basename(out_dir) + '.log'
    _log_f     = open(f'{out_dir}/train.log', 'w', buffering=1)
    _log_f2    = open(f'{_logs_dir}/{_log_name}', 'w', buffering=1)
    _orig_print = builtins.print
    def print(*args, **kwargs):
        kwargs.setdefault('flush', True)
        _orig_print(*args, **kwargs)
        _kw = {k: v for k, v in kwargs.items() if k != 'file'}
        _orig_print(*args, file=_log_f,  **_kw)
        _orig_print(*args, file=_log_f2, **_kw)

    print(
        f"[exp={cfg.name}] [mode={mode_tag}] [vmc={args.vmc_mode}] "
        f"[mask={args.mask}] [mono_w={args.mono_w}] prompt: {cfg.prompt}"
    )

    # ── Load ModelScope T2V ───────────────────────────
    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16,
    ).to(device)

    unet      = pipe.unet
    vae       = pipe.vae
    scheduler = pipe.scheduler
    unet.requires_grad_(False)
    vae.requires_grad_(False)

    # UNet 내부 temporal feature/attention을 hook으로 추적·저장·비교하기 위한 manager
    hook_manager    = TemporalHookManager(unet) if args.vmc_mode == "a2" else None
    text_embeddings = get_text_embeddings(pipe, cfg.prompt, device)

    base_shapes  = cfg.base_shapes
    shape_groups = cfg.shape_groups
    N_paths      = len(base_shapes)

    # ── delta / keyframe 초기화 ───────────────────────
    def _init_delta(shape):
        d = torch.zeros(shape, device=device)
        # scale channel은 additive 방식으로 변경됨 (apply_delta: 1.0 + delta[3]*0.1)
        # → 초기값 0이 "크기 그대로(scale=1.0)"를 의미 (기존 1.0에서 변경)
        if args.delta_init == "random":
            d[..., :2] = torch.randn_like(d[..., :2]) * args.delta_init_scale
        return d

    if args.keyframe:
        # ── CSS Keyframe 모드 ──────────────────────────
        assert cfg.path_to_group, \
            f"experiments.py의 {cfg.name}에 path_to_group이 정의되지 않았습니다."
        if args.delta_init != "zeros":
            print(f"[warn] --keyframe 모드에서 --delta_init={args.delta_init}은 무시됩니다. "
                  f"keyframe은 항상 zeros+scale=1.0으로 초기화됩니다.")

        kf_module = KeyframeDelta(
            group_names=cfg.group_names,
            N_paths=N_paths,
            n_keyframes=args.n_keyframes,
            T_frames=cfg.T_frames,
            device=device,
        )
        # kf_bias: cfg에 정의된 그룹별 초기값 bias 적용
        # {group_name: (channel_idx, start, end)} → linspace로 keyframe 초기화
        if cfg.kf_bias:
            with torch.no_grad():
                for gname, (ch, start, end) in cfg.kf_bias.items():
                    g_idx = kf_module._group_idx.get(gname)
                    if g_idx is not None:
                        kf_module.keyframe_values.data[g_idx, :, ch] = \
                            torch.linspace(start, end, args.n_keyframes, device=device)

        optimizer = torch.optim.Adam(kf_module.parameters(), lr=cfg.lr)

        # --no_scale: scale channel(ch3) gradient 차단 → tx/ty에만 집중
        if args.no_scale:
            scale_ch_mask = torch.ones(1, 1, 4, device=device)
            scale_ch_mask[..., 3] = 0.0
            kf_module.keyframe_values.register_hook(lambda grad: grad * scale_ch_mask)
            kf_module.path_keyframe_values.register_hook(lambda grad: grad * scale_ch_mask)
            print("[no_scale] scale channel(ch3) gradient 차단")

        # Gradient masking: fixed_paths의 group/path keyframe gradient 차단
        mobile_paths = list(range(N_paths))
        if args.mask and cfg.fixed_paths:
            mobile_paths = [i for i in range(N_paths) if i not in cfg.fixed_paths]

            # group_mask: fixed 그룹 전체 차단
            group_mask = torch.ones(kf_module.num_groups, 1, 1, device=device)
            for g, gname in enumerate(kf_module.group_names):
                paths_in_g = [p for p, gn in cfg.path_to_group.items() if gn == gname]
                if all(p in cfg.fixed_paths for p in paths_in_g):
                    group_mask[g] = 0.0
            kf_module.keyframe_values.register_hook(lambda grad: grad * group_mask)

            # path_mask: fixed path 개별 차단
            path_mask = torch.ones(N_paths, 1, 1, device=device)
            for p in cfg.fixed_paths:
                path_mask[p] = 0.0
            kf_module.path_keyframe_values.register_hook(lambda grad: grad * path_mask)

            print(f"[mask] fixed={cfg.fixed_paths}  mobile={mobile_paths}")

    else:
        # ── 기존 delta 모드 ────────────────────────────
        delta_paths = nn.Parameter(_init_delta((N_paths, cfg.T_frames, 4)))

        if args.delta_mode == "hierarchical":
            delta_groups = [
                nn.Parameter(_init_delta((1, cfg.T_frames, 4)))
                for _ in cfg.group_counts
            ]
            optimizer = torch.optim.Adam(delta_groups + [delta_paths], lr=cfg.lr)
        else:
            delta_groups = []
            optimizer = torch.optim.Adam([delta_paths], lr=cfg.lr)

        # Gradient masking: path-level
        mobile_paths = list(range(N_paths))
        if args.mask and cfg.fixed_paths:
            mobile_paths = [i for i in range(N_paths) if i not in cfg.fixed_paths]
            path_mask = torch.ones(N_paths, 1, 1, device=device)
            path_mask[cfg.fixed_paths] = 0.0
            delta_paths.register_hook(lambda g: g * path_mask)
            print(f"[mask] fixed={cfg.fixed_paths}  mobile={mobile_paths}")

            if args.delta_mode == "hierarchical":
                start = 0
                for g, (dg, cnt) in enumerate(zip(delta_groups, cfg.group_counts)):
                    group_path_ids = list(range(start, start + cnt))
                    if all(p in cfg.fixed_paths for p in group_path_ids):
                        dg.register_hook(lambda grad: torch.zeros_like(grad))
                        print(f"[mask] group {cfg.group_names[g]} delta도 차단")
                    start += cnt

    # ── Training loop ─────────────────────────────────
    for i in range(1, cfg.n_iters + 1):
        optimizer.zero_grad()

        # delta 계산
        if args.keyframe:
            delta = kf_module.get_path_delta(cfg.path_to_group)  # (N_paths, T_frames, 4)
        elif args.delta_mode == "hierarchical":
            group_delta = torch.cat([
                dg.expand(cnt, -1, -1)
                for dg, cnt in zip(delta_groups, cfg.group_counts)
            ], dim=0)
            delta = group_delta + delta_paths
        else:
            delta = delta_paths

        # Apply delta → render
        frames_shapes = apply_delta(base_shapes, delta, accum=False if args.keyframe else args.accum)
        pixel_frames  = torch.stack([
            render_frame(frame_shapes, shape_groups, cfg.canvas_size, seed=t)
            for t, frame_shapes in enumerate(frames_shapes)
        ])

        # SDS / VMC loss
        if args.vmc_mode == "off":
            loss = sds_loss(unet, vae, scheduler, pixel_frames, text_embeddings, t_range=cfg.t_range)
        else:
            loss = vmc_loss(
                unet, vae, scheduler, pixel_frames, text_embeddings,
                mode=args.vmc_mode,
                hook_manager=hook_manager,
                temporal_lambda=args.vmc_lambda,
                t_range=cfg.t_range,
            )

        # Monotonic constraint loss (keyframe 전용, cfg.mono_groups에 명시된 그룹만 적용)
        if args.keyframe and args.mono_w > 0.0 and cfg.mono_groups:
            axis_idx = 0 if args.mono_axis == "tx" else 1
            mono_group_ids = [
                g for g, gname in enumerate(kf_module.group_names)
                if gname in cfg.mono_groups
            ]
            if mono_group_ids:
                kf_axis = kf_module.keyframe_values[mono_group_ids, :, axis_idx]
                if args.mono_axis == "ty":
                    violations = F.relu(kf_axis[:, 1:] - kf_axis[:, :-1])
                else:
                    violations = F.relu(kf_axis[:, :-1] - kf_axis[:, 1:])
                loss = loss + args.mono_w * violations.pow(2).mean()

        # Smooth loss (accum 모드 전용)
        if not args.keyframe and args.accum and args.smooth_w > 0.0:
            smooth_loss = (delta[:, 1:, :2] - delta[:, :-1, :2]).pow(2).mean()
            loss = loss + args.smooth_w * smooth_loss

        loss.backward()

        # ── gradient 크기 디버그 (iter 50마다) ─────────
        if i % 50 == 0 and args.keyframe:
            with torch.no_grad():
                gv = kf_module.keyframe_values.grad
                gp = kf_module.path_keyframe_values.grad
                gv_str = f"{gv.abs().max().item():.2e}" if gv is not None else "None"
                gp_str = f"{gp.abs().max().item():.2e}" if gp is not None else "None"
                print(f"  [grad] kf_values.max={gv_str}  path_kf_values.max={gp_str}")

        optimizer.step()

        # ── 로깅 ──────────────────────────────────────
        if i % 50 == 0:
            if args.keyframe:
                # keyframe_values 직접 출력 (step 이후 최신값 기준으로 통일)
                with torch.no_grad():
                    delta = kf_module.get_path_delta(cfg.path_to_group)
                kf_vals = kf_module.keyframe_values.detach().cpu()   # (G, K, 4)
                p_vals  = kf_module.path_keyframe_values.detach().cpu()  # (P, K, 4)
                ch_names = ["tx", "ty", "rot", "sc"]
                ch_fmt   = ["{:+.1f}", "{:+.1f}", "{:+.2f}", "{:+.2f}"]
                kf_log = " | ".join(
                    gname + " " + " ".join(
                        f"{ch}[{' '.join(fmt.format(v) for v in kf_vals[g, :, c].tolist())}]"
                        for c, (ch, fmt) in enumerate(zip(ch_names, ch_fmt))
                    )
                    for g, gname in enumerate(kf_module.group_names)
                )
                path_log = "path " + " ".join(
                    f"p{p}(" + " ".join(
                        f"{ch}[{' '.join(fmt.format(v) for v in p_vals[p, :, c].tolist())}]"
                        for c, (ch, fmt) in enumerate(zip(ch_names, ch_fmt))
                    ) + ")"
                    for p in range(kf_module.N_paths)
                )
                log = kf_log + " | " + path_log
            elif args.delta_mode == "hierarchical":
                group_log = " | ".join(
                    f"{name}_delta {dg.abs().mean().item():.6f}"
                    for name, dg in zip(cfg.group_names, delta_groups)
                )
                log = f"{group_log} | paths_delta {delta_paths.abs().mean().item():.6f}"
            else:
                mobile_abs = delta[mobile_paths].abs().mean().item() if mobile_paths else 0.0
                fixed_abs  = delta[cfg.fixed_paths].abs().mean().item() if cfg.fixed_paths else 0.0
                log = f"mobile_delta {mobile_abs:.6f} | fixed_delta {fixed_abs:.6f}"

            tx_path      = mobile_paths[0] if mobile_paths else 0
            tx_per_frame = delta[tx_path, :, 0].detach().cpu().tolist()
            tx_str       = " ".join(f"{v:+.1f}" for v in tx_per_frame)
            print(
                f"iter {i:04d} | loss {loss.item():.4f} | {log} | "
                f"tx[{tx_path}]: [{tx_str}]"
            )
            save_gif(pixel_frames, f"{out_dir}/output_iter{i:04d}.gif")

    if hook_manager is not None:
        hook_manager.remove()
    _log_f.close()
    _log_f2.close()


if __name__ == "__main__":
    main()
