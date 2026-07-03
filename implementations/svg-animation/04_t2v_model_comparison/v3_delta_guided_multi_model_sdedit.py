#!/usr/bin/env python3
"""
v3_delta_guided_multi_model_sdedit.py — SVG Delta-guided SDEdit 비디오 생성 실험 (최신본)

각 프레임의 시작 latent를 SVG delta로 재구성 후 SDEdit 추론.
v1/v2와 달리 실제 delta 기반 모션을 프레임에 반영한다 — 이 트랙의 최종 버전.

Usage:
  python v3_delta_guided_multi_model_sdedit.py --model cogvideox_sdedit --exp smoke
  python v3_delta_guided_multi_model_sdedit.py --model modelscope --exp all --delta_scale 5.0
  python v3_delta_guided_multi_model_sdedit.py --model all --exp all --clip
"""

import os
import sys
import csv
import argparse
import subprocess
import numpy as np
from pathlib import Path
from dataclasses import dataclass

import torch

_THIS_DIR = Path(__file__).resolve().parent


# ── Configuration ──────────────────────────────────────────────────────────────
@dataclass
class Config:
    common_dir:   Path = _THIS_DIR.parent / 'common'
    base_dir:     Path = _THIS_DIR / 'inference_test'
    hf_cache:     str  = str(_THIS_DIR.parent / 'hf_cache')
    canvas_size:  int  = 512
    fps:          int  = 8
    seed:         int  = 42

CFG = Config()

sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(CFG.common_dir))
os.environ.update({
    'HF_HOME':            CFG.hf_cache,
    'TRANSFORMERS_CACHE': CFG.hf_cache,
})

FRAMES_DIR = CFG.base_dir / 'frames'

# 모델별 필요한 프레임 수
T_FRAMES = {
    "modelscope":       16,  # 2D VAE per-frame, 16 pixel frames
    "cogvideox":         1,  # I2V: frame0 하나만 사용
    "cogvideox_sdedit": 13,  # 3D VAE, 13 latent frames
    "videocrafter2":    16,  # placeholder
}

PROMPTS = {
    "smoke":    "smoke rising from a chimney on a house, the house stays still",
    "campfire": "a campfire with flames flickering and rising upward, logs stay on the ground",
    "balloon":  "a red hot air balloon moving from left to right across the sky, slowly drifting rightward",
}

ALL_MODELS = ["modelscope", "cogvideox", "cogvideox_sdedit", "videocrafter2"]
ALL_EXPS   = ["smoke", "campfire", "balloon"]


# ── Delta 생성 ─────────────────────────────────────────────────────────────────
def make_animation_delta(exp_name: str, N_paths: int, T_frames: int,
                         scale: float = 1.0) -> torch.Tensor:
    """
    실험별 SVG 애니메이션 delta 생성.
    delta: (N_paths, T_frames, 4) = [tx, ty, rotate, scale_factor]
    scale=0: 모든 프레임 동일 (frame0 반복, 기준선 비교용)
    """
    delta = torch.zeros(N_paths, T_frames, 4)
    delta[..., 3] = 1.0  # scale_factor=1.0 (크기 유지)

    if scale == 0.0:
        return delta

    t = torch.arange(T_frames).float()  # [0, 1, ..., T-1]

    if exp_name == "smoke":
        # house (idx 0, 1): 고정
        # smoke circles (idx 2, 3, 4): 위로 상승
        for i in [2, 3, 4]:
            delta[i, :, 1] = -t * scale * 3.0          # ty: 위로

    elif exp_name == "campfire":
        # logs (idx 0, 1): 고정
        # flames (idx 2, 3, 4): 위로 상승 + 좌우 흔들림
        for i, amp in zip([2, 3, 4], [2.0, 3.0, 4.0]):
            delta[i, :, 0] = torch.sin(t * 0.8) * scale * amp  # tx: 흔들림
            delta[i, :, 1] = -t * scale * 1.5                  # ty: 위로

    elif exp_name == "balloon":
        # basket + balloon (idx 0, 1): 오른쪽 + 위로
        for i in [0, 1]:
            delta[i, :, 0] = t * scale * 4.0           # tx: 오른쪽
            delta[i, :, 1] = -t * scale * 2.0          # ty: 위로
        # clouds (idx 2, 3, 4): 왼쪽으로 흐름
        for i in [2, 3, 4]:
            delta[i, :, 0] = -t * scale * 3.0          # tx: 왼쪽

    return delta


# ── SVG 렌더링 유틸 ────────────────────────────────────────────────────────────
def _render_scene(shapes, shape_groups, W: int, H: int) -> np.ndarray:
    """DiffVG 렌더 → (H, W, 3) uint8"""
    import pydiffvg
    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, shape_groups)
    img = pydiffvg.RenderFunction.apply(W, H, 2, 2, 0, None, *scene_args)
    alpha      = img[..., 3:4]
    composited = img[..., :3] * alpha + (1 - alpha)
    return (composited.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)


def extract_svg_frames():
    """frame0 PNG 추출 — cogvideox I2V용 (512×512)."""
    import imageio
    from scene_configs import EXPERIMENTS

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for exp_name, make_fn in EXPERIMENTS.items():
        out_path = FRAMES_DIR / f"{exp_name}_frame0.png"
        if out_path.exists():
            print(f"[frames] {out_path.name} already exists, skipping")
            continue
        try:
            scene    = make_fn(device)
            frame_np = _render_scene(scene.base_shapes, scene.shape_groups,
                                     CFG.canvas_size, CFG.canvas_size)
            imageio.imwrite(str(out_path), frame_np)
            print(f"[frames] saved {out_path}")
        except Exception as e:
            print(f"[frames] {exp_name} 추출 실패: {e}")


def extract_delta_frames(exp_name: str, delta: torch.Tensor, T_frames: int) -> list:
    """
    SVG delta 적용 → T_frames개 프레임 렌더링 (512×512).
    delta: (N_paths, T_frames, 4)
    returns: list[Path]  — T_frames개 PNG 경로
    """
    import imageio
    from scene_configs import EXPERIMENTS
    from delta_applicator import apply_delta

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scene  = EXPERIMENTS[exp_name](device)

    # (exp, scale, T) 조합으로 캐시 디렉토리 구분
    max_tx = delta[..., :2].abs().max().item()
    tag    = f"{exp_name}_s{max_tx:.1f}_T{T_frames}"
    out_dir = FRAMES_DIR / f"delta_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # delta T차원을 모델 T_frames에 맞게 패딩/자름
    if delta.shape[1] < T_frames:
        pad = torch.zeros(delta.shape[0], T_frames - delta.shape[1], 4)
        pad[..., 3] = 1.0
        delta = torch.cat([delta, pad], dim=1)
    delta = delta[:, :T_frames].to(device)

    animated = apply_delta(scene.base_shapes, delta, accum=False)

    paths = []
    for t, frame_shapes in enumerate(animated):
        out_path = out_dir / f"frame_{t:02d}.png"
        if not out_path.exists():
            frame_np = _render_scene(frame_shapes, scene.shape_groups,
                                     CFG.canvas_size, CFG.canvas_size)
            imageio.imwrite(str(out_path), frame_np)
        paths.append(out_path)

    print(f"[delta_frames] {tag} → {out_dir}")
    return paths


# ── Utilities ─────────────────────────────────────────────────────────────────
def to_uint8(frames: np.ndarray) -> np.ndarray:
    if frames.dtype != np.uint8:
        frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    return frames


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    if frames.shape[1] == size and frames.shape[2] == size:
        return frames
    from PIL import Image
    return np.stack([np.array(Image.fromarray(f).resize((size, size))) for f in frames])


# ── Model Runners ──────────────────────────────────────────────────────────────
def run_modelscope(prompt: str, frame_paths: list, device: torch.device) -> np.ndarray:
    """
    ModelScope T2V SDEdit.
    frame_paths: 16개 PNG (delta 적용된 SVG 프레임들)
    각 프레임을 VAE encode → noise t=300 추가 → custom denoising loop.
    """
    from diffusers import DiffusionPipeline
    from PIL import Image

    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b",
        torch_dtype=torch.float16,
        cache_dir=CFG.hf_cache,
    ).to(device)

    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt, device=device, num_images_per_prompt=1,
        do_classifier_free_guidance=True, negative_prompt="",
    )
    text_embeddings = torch.cat([negative_prompt_embeds, prompt_embeds])  # (2, 77, 768)

    t_start  = 300
    timestep = torch.tensor([t_start], device=device)

    # ── 각 프레임 → VAE encode → noise 추가 ────────────────────────────────
    frames_latent = []
    for path in frame_paths:
        pil    = Image.open(str(path)).convert("RGB").resize((256, 256))
        tensor = (
            torch.tensor(np.array(pil), dtype=torch.float16, device=device)
            / 255.0 * 2.0 - 1.0
        ).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 256, 256)

        with torch.no_grad():
            lat = (pipe.vae.encode(tensor).latent_dist.sample()
                   * pipe.vae.config.scaling_factor)  # (1, 4, h, w)

        frames_latent.append(pipe.scheduler.add_noise(lat, torch.randn_like(lat), timestep))

    latents = torch.stack(frames_latent, dim=2)  # (1, 4, T, h, w)

    # ── Custom denoising loop ────────────────────────────────────────────────
    pipe.scheduler.set_timesteps(50, device=device)
    timesteps      = [t for t in pipe.scheduler.timesteps if t <= t_start]
    guidance_scale = 7.5

    with torch.no_grad():
        for t in timesteps:
            lmi  = pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
            pred = pipe.unet(lmi, t, encoder_hidden_states=text_embeddings).sample
            pred_u, pred_t = pred.chunk(2)
            pred = pred_u + guidance_scale * (pred_t - pred_u)

            b, c, f, h, w = latents.shape
            lf = latents.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
            pf = pred.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
            lf = pipe.scheduler.step(pf, t, lf).prev_sample
            latents = lf.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4)

    print(f"  latent min/max: {latents.min().item():.3f} / {latents.max().item():.3f}")

    # ── VAE decode ───────────────────────────────────────────────────────────
    with torch.no_grad():
        b, c, f, h, w = latents.shape
        ld  = (latents / pipe.vae.config.scaling_factor).permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
        dec = pipe.vae.decode(ld).sample
        dec = (dec / 2 + 0.5).clamp(0, 1)

    print(f"  frames min/max: {dec.min().item():.3f} / {dec.max().item():.3f}")
    return dec.permute(0, 2, 3, 1).cpu().float().numpy()  # (T, H, W, 3)


def run_cogvideox(prompt: str, frame0_path: Path, device: torch.device) -> np.ndarray:
    """CogVideoX-5b I2V: 표준 파이프라인 (frame0 image conditioning)."""
    from diffusers import CogVideoXImageToVideoPipeline
    from diffusers.utils import load_image

    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"  VRAM: {free_mem/1e9:.1f}GB free / {total_mem/1e9:.1f}GB total")

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        "THUDM/CogVideoX-5b-I2V",
        torch_dtype=torch.bfloat16,
        cache_dir=CFG.hf_cache,
    ).to(device)

    image     = load_image(str(frame0_path)).resize((CFG.canvas_size, CFG.canvas_size))
    generator = torch.Generator(device=device).manual_seed(CFG.seed)
    result    = pipe(
        image=image, prompt=prompt,
        num_frames=8, guidance_scale=6.0,
        generator=generator, output_type="np",
    )
    raw = result.frames
    if isinstance(raw, list):
        raw = np.stack([np.array(f) for f in raw[0]])
    else:
        raw = raw[0]
    return raw


def run_cogvideox_sdedit(prompt: str, frame_paths: list, device: torch.device) -> np.ndarray:
    """
    CogVideoX-5b T2V SDEdit.
    frame_paths: 13개 PNG (delta 적용된 SVG 프레임들)
    각 프레임을 3D VAE encode → noise t=300 추가 → transformer denoising loop.
    """
    from diffusers import CogVideoXPipeline
    from PIL import Image

    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"  VRAM: {free_mem/1e9:.1f}GB free / {total_mem/1e9:.1f}GB total")

    pipe = CogVideoXPipeline.from_pretrained(
        "THUDM/CogVideoX-5b",
        torch_dtype=torch.bfloat16,
        cache_dir=CFG.hf_cache,
    )
    pipe.enable_model_cpu_offload()

    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt, negative_prompt="",
        do_classifier_free_guidance=True, num_videos_per_prompt=1,
        device=device, dtype=torch.bfloat16,
    )
    text_embeddings = torch.cat([negative_prompt_embeds, prompt_embeds])

    H, W     = 480, 480
    t_start  = 300
    timestep = torch.tensor([t_start], device=device)
    T_LATENT = len(frame_paths)

    # ── 각 프레임 → 3D VAE encode → noise 추가 ──────────────────────────────
    pipe.vae = pipe.vae.to(device)
    frames_latent = []
    for path in frame_paths:
        pil    = Image.open(str(path)).convert("RGB").resize((W, H))
        tensor = (
            torch.tensor(np.array(pil), dtype=torch.bfloat16).to(device)
            / 255.0 * 2.0 - 1.0
        ).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # (1, 3, 1, H, W)

        with torch.no_grad():
            lat = (pipe.vae.encode(tensor).latent_dist.sample()
                   * pipe.vae.config.scaling_factor)  # (1, C, 1, h, w)

        lat_2d = lat.permute(0, 2, 1, 3, 4)[:, 0]   # (1, C, h, w)
        frames_latent.append(
            pipe.scheduler.add_noise(lat_2d, torch.randn_like(lat_2d), timestep)
        )

    latents = torch.stack(frames_latent, dim=1)  # (1, T_LATENT, C, h, w)
    print(f"  latents shape: {latents.shape}")

    # ── Rotary positional embeddings (선택적) ────────────────────────────────
    image_rotary_emb = None
    if (hasattr(pipe, '_prepare_rotary_positional_embeddings')
            and getattr(pipe.transformer.config, 'use_rotary_positional_embeddings', False)):
        try:
            image_rotary_emb = pipe._prepare_rotary_positional_embeddings(H, W, T_LATENT, device)
        except Exception as e:
            print(f"  rotary emb skipped: {e}")

    # ── Custom denoising loop ────────────────────────────────────────────────
    pipe.scheduler.set_timesteps(50, device=device)
    timesteps      = [t for t in pipe.scheduler.timesteps if t <= t_start]
    guidance_scale = 6.0

    pipe.transformer = pipe.transformer.to(device)
    with torch.no_grad():
        for t in timesteps:
            lmi    = pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
            kwargs = dict(
                hidden_states=lmi,
                encoder_hidden_states=text_embeddings.to(device),
                timestep=t, return_dict=False,
            )
            if image_rotary_emb is not None:
                kwargs['image_rotary_emb'] = image_rotary_emb

            pred = pipe.transformer(**kwargs)[0]
            pred_u, pred_t = pred.chunk(2)
            pred = pred_u + guidance_scale * (pred_t - pred_u)
            latents = pipe.scheduler.step(pred, t, latents).prev_sample

    print(f"  latent min/max: {latents.min().item():.3f} / {latents.max().item():.3f}")

    # ── VAE decode ───────────────────────────────────────────────────────────
    pipe.vae = pipe.vae.to(device)
    with torch.no_grad():
        ld  = latents.permute(0, 2, 1, 3, 4) / pipe.vae.config.scaling_factor
        dec = pipe.vae.decode(ld).sample          # (1, 3, T, H, W)
        dec = (dec / 2 + 0.5).clamp(0, 1)

    print(f"  frames min/max: {dec.min().item():.3f} / {dec.max().item():.3f}")
    return dec[0].permute(1, 2, 3, 0).cpu().float().numpy()  # (T, H, W, 3)


def run_videocrafter2(prompt: str, frame_paths: list, device: torch.device) -> np.ndarray:
    del prompt, frame_paths, device
    raise NotImplementedError("VideoCrafter2 로드 코드를 연결해주세요")


MODEL_RUNNERS = {
    "modelscope":       run_modelscope,
    "cogvideox":        run_cogvideox,
    "cogvideox_sdedit": run_cogvideox_sdedit,
    "videocrafter2":    run_videocrafter2,
}


# ── Inference ─────────────────────────────────────────────────────────────────
def run_single_inference(model_name: str, exp_name: str,
                         delta_scale: float = 1.0, delta_seed: int = 42):
    import imageio
    from scene_configs import EXPERIMENTS

    tag      = f"[{model_name:<16}| {exp_name}]"
    out_dir  = CFG.base_dir / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{exp_name}.gif"
    prompt   = PROMPTS[exp_name]
    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(CFG.seed)
    print(f"{tag} inference 시작... (delta_scale={delta_scale})")

    runner = MODEL_RUNNERS.get(model_name)
    if runner is None:
        print(f"{tag} [SKIP] 알 수 없는 모델")
        return

    try:
        if model_name == "cogvideox":
            # I2V: frame0 하나만 사용
            frame0    = FRAMES_DIR / f"{exp_name}_frame0.png"
            frames_np = runner(prompt, frame0, device)
        else:
            T       = T_FRAMES[model_name]
            scene   = EXPERIMENTS[exp_name](device)
            N_paths = len(scene.base_shapes)
            delta   = make_animation_delta(exp_name, N_paths, T, scale=delta_scale)
            torch.manual_seed(delta_seed)  # delta 기반 noise 재현성
            frame_paths = extract_delta_frames(exp_name, delta, T)
            frames_np   = runner(prompt, frame_paths, device)

        frames_np = to_uint8(frames_np)
        frames_np = resize_frames(frames_np, CFG.canvas_size)
        imageio.mimsave(str(out_path), frames_np, fps=CFG.fps)
        print(f"{tag} 저장 완료: {out_path}")

    except NotImplementedError as e:
        print(f"{tag} [SKIP] {e}")
    except Exception as e:
        print(f"{tag} [ERROR] {e}")
    finally:
        torch.cuda.empty_cache()


# ── CLIP Score ────────────────────────────────────────────────────────────────
def compute_clip_scores(models: list, exps: list):
    import imageio
    from PIL import Image
    from transformers import CLIPProcessor, CLIPModel

    print("\n[CLIP] 모델 로드 중...")
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        cache_dir=CFG.hf_cache,
        use_safetensors=True,
    ).eval()
    clip_proc = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32",
        cache_dir=CFG.hf_cache,
    )

    def clip_score(pil_img: Image.Image, text: str) -> float:
        inputs = clip_proc(text=[text], images=pil_img, return_tensors="pt", padding=True)
        with torch.no_grad():
            img_emb = clip_model.get_image_features(pixel_values=inputs['pixel_values'])
            txt_emb = clip_model.get_text_features(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
            )
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        return (img_emb * txt_emb).sum().item()

    rows     = []
    csv_path = CFG.base_dir / 'clip_scores.csv'

    for model_name in models:
        for exp_name in exps:
            gif_path = CFG.base_dir / model_name / f"{exp_name}.gif"
            if not gif_path.exists():
                print(f"[CLIP] {gif_path} not found, skipping")
                continue
            try:
                prompt     = PROMPTS[exp_name]
                frames_raw = imageio.mimread(str(gif_path))
                pil_frames = [Image.fromarray(np.array(f)[..., :3]) for f in frames_raw]
                scores     = [clip_score(f, prompt) for f in pil_frames]

                row = {
                    "model":      model_name,
                    "experiment": exp_name,
                    "frame0":     f"{scores[0]:.4f}",
                    "frame_last": f"{scores[-1]:.4f}",
                    "mean":       f"{np.mean(scores):.4f}",
                }
                rows.append(row)
                print(f"[CLIP] {model_name:<16} | {exp_name:<10} | "
                      f"f0={scores[0]:.4f}  fL={scores[-1]:.4f}  mean={np.mean(scores):.4f}")
            except Exception as e:
                print(f"[CLIP] {model_name}/{exp_name} 실패: {e}")

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["model", "experiment", "frame0", "frame_last", "mean"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[CLIP] 결과 저장: {csv_path}")
    print(f"\n{'model':<18} {'experiment':<12} {'frame0':>8} {'frame_last':>10} {'mean':>8}")
    print("-" * 62)
    for r in rows:
        print(f"{r['model']:<18} {r['experiment']:<12} {r['frame0']:>8} {r['frame_last']:>10} {r['mean']:>8}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SVG Delta-guided SDEdit 비디오 생성")
    parser.add_argument('--model',       default='all', choices=ALL_MODELS + ['all'])
    parser.add_argument('--exp',         default='all', choices=ALL_EXPS   + ['all'])
    parser.add_argument('--clip',        action='store_true', help="CLIP score 계산 및 저장")
    parser.add_argument('--delta_scale', type=float, default=1.0,
                        help="SVG 애니메이션 delta 크기 (0=frame0 반복, 기준선 비교용)")
    parser.add_argument('--delta_seed',  type=int,   default=42,
                        help="noise 재현성용 seed")
    parser.add_argument('--_run_single', nargs=4,
                        metavar=('MODEL', 'EXP', 'DSCALE', 'DSEED'),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._run_single:
        model, exp, dscale, dseed = args._run_single
        run_single_inference(model, exp, float(dscale), int(dseed))
        return

    models = ALL_MODELS if args.model == 'all' else [args.model]
    exps   = ALL_EXPS   if args.exp   == 'all' else [args.exp]

    extract_svg_frames()  # cogvideox I2V용 frame0 추출

    for model_name in models:
        for exp_name in exps:
            out_path = CFG.base_dir / model_name / f"{exp_name}.gif"
            if out_path.exists():
                print(f"[{model_name} | {exp_name}] 이미 존재, skip")
                continue

            print(f"[{model_name} | {exp_name}] subprocess 실행...")
            result = subprocess.run(
                [sys.executable, __file__,
                 '--_run_single', model_name, exp_name,
                 str(args.delta_scale), str(args.delta_seed)],
                capture_output=False,
            )
            if result.returncode != 0:
                print(f"[{model_name} | {exp_name}] ⚠ 실패 (exit code {result.returncode})")

    if args.clip:
        compute_clip_scores(models, exps)


if __name__ == '__main__':
    main()
