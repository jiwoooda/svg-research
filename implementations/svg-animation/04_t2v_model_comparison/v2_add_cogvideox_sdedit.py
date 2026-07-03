#!/usr/bin/env python3
"""
v2_add_cogvideox_sdedit.py — SVG 기반 비디오 모델 비교 실험 스크립트 (2번째 버전)

v1(frame0 + 프레임별 progressive noise)에 CogVideoX-5b T2V SDEdit 비교군을 추가한 버전.
아직 delta 기반 모션은 반영되지 않음 (frame0 고정 반복) — v3에서 추가됨.

Usage:
  python v2_add_cogvideox_sdedit.py --model all --exp all --clip
  python v2_add_cogvideox_sdedit.py --model cogvideox --exp smoke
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
    num_frames:   int  = 8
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

PROMPTS = {
    "smoke":    "smoke rising from a chimney on a house, the house stays still",
    "campfire": "a campfire with flames flickering and rising upward, logs stay on the ground",
    "balloon":  "a red hot air balloon moving from left to right across the sky, slowly drifting rightward",
}

ALL_MODELS = ["modelscope", "cogvideox", "videocrafter2", "cogvideox_sdedit"]
ALL_EXPS   = ["smoke", "campfire", "balloon"]


# ── Model Implementations (Strategy 패턴) ─────────────────────────────────────
def run_modelscope(prompt: str, frame0_path: Path, device: torch.device) -> np.ndarray:
    """SDEdit: encode SVG frame0 → add noise at t_start → denoise from t_start → 0."""
    from diffusers import DiffusionPipeline
    from PIL import Image

    pipe = DiffusionPipeline.from_pretrained(
        "damo-vilab/text-to-video-ms-1.7b",
        torch_dtype=torch.float16,
        cache_dir=CFG.hf_cache,
    ).to(device)

    # ── Text embeddings ──────────────────────────────────────────────────────
    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt="",
    )
    text_embeddings = torch.cat([negative_prompt_embeds, prompt_embeds])  # (2, 77, 768)

    # ── SVG frame0 → single-frame latent ────────────────────────────────────
    # 512 PNG를 256으로 리사이즈 (256 버전은 좌표계 불일치로 흰 이미지일 수 있음)
    frame0_pil = Image.open(str(frame0_path)).convert("RGB").resize((256, 256))
    frame0_tensor = (
        torch.tensor(np.array(frame0_pil), dtype=torch.float16, device=device) / 255.0 * 2.0 - 1.0
    ).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    with torch.no_grad():
        latent = (
            pipe.vae.encode(frame0_tensor).latent_dist.sample()
            * pipe.vae.config.scaling_factor
        )  # (1, 4, h, w)

    # ── 균일 noise level: t=300 (CogVideoX 비교를 위한 통일 세팅) ────────────
    T_VIDEO = 16
    t_start  = 300
    timestep = torch.tensor([t_start], device=device)

    frames_latent = []
    for i in range(T_VIDEO):
        noisy = pipe.scheduler.add_noise(latent, torch.randn_like(latent), timestep)
        frames_latent.append(noisy)

    # (1, 4, 16, h, w)  — ModelScope UNet3D expects (B, C, F, H, W)
    latents = torch.stack(frames_latent, dim=2)

    # ── Custom denoising loop ────────────────────────────────────────────────
    pipe.scheduler.set_timesteps(50, device=device)
    timesteps = [t for t in pipe.scheduler.timesteps if t <= t_start]
    guidance_scale = 7.5

    with torch.no_grad():
        for t in timesteps:
            latent_model_input = torch.cat([latents] * 2)                           # (2, C, F, H, W)
            latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)
            noise_pred = pipe.unet(
                latent_model_input, t, encoder_hidden_states=text_embeddings
            ).sample                                                                 # (2, C, F, H, W)

            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # scheduler.step works per-frame: reshape (1,C,F,H,W) ↔ (F,C,H,W)
            bsz, channel, frames, h, w = latents.shape
            latents_flat    = latents.permute(0, 2, 1, 3, 4).reshape(bsz * frames, channel, h, w)
            noise_pred_flat = noise_pred.permute(0, 2, 1, 3, 4).reshape(bsz * frames, channel, h, w)
            latents_flat    = pipe.scheduler.step(noise_pred_flat, t, latents_flat).prev_sample
            latents = latents_flat.reshape(bsz, frames, channel, h, w).permute(0, 2, 1, 3, 4)

    print(f"  latent min/max: {latents.min().item():.3f} / {latents.max().item():.3f}")

    # ── VAE decode ───────────────────────────────────────────────────────────
    with torch.no_grad():
        bsz, c, f, h, w = latents.shape
        latents_decode = (latents / pipe.vae.config.scaling_factor).permute(0, 2, 1, 3, 4).reshape(bsz * f, c, h, w)
        frames_decoded = pipe.vae.decode(latents_decode).sample
        frames_decoded = (frames_decoded / 2 + 0.5).clamp(0, 1)

    print(f"  frames min/max: {frames_decoded.min().item():.3f} / {frames_decoded.max().item():.3f}")
    return frames_decoded.permute(0, 2, 3, 1).cpu().float().numpy()  # (16, H, W, 3)


def run_cogvideox(prompt: str, frame0_path: Path, device: torch.device) -> np.ndarray:
    from diffusers import CogVideoXImageToVideoPipeline
    from diffusers.utils import load_image

    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"  VRAM: {free_mem/1e9:.1f}GB free / {total_mem/1e9:.1f}GB total")

    def _load(dtype):
        return CogVideoXImageToVideoPipeline.from_pretrained(
            "THUDM/CogVideoX-5b-I2V",
            torch_dtype=dtype,
            cache_dir=CFG.hf_cache,
        ).to(device)

    try:
        pipe = _load(torch.bfloat16)
    except torch.cuda.OutOfMemoryError:
        print("  OOM — bfloat16 fallback 재시도")
        torch.cuda.empty_cache()
        pipe = _load(torch.bfloat16)

    cfg_scale = getattr(pipe, 'guidance_scale', 6.0)
    print(f"  image_cfg_scale: {cfg_scale}")

    image     = load_image(str(frame0_path)).resize((CFG.canvas_size, CFG.canvas_size))
    generator = torch.Generator(device=device).manual_seed(CFG.seed)
    result    = pipe(
        image=image,
        prompt=prompt,
        num_frames=CFG.num_frames,
        guidance_scale=cfg_scale,
        generator=generator,
        output_type="np",
    )
    raw = result.frames
    if isinstance(raw, list):
        raw = np.stack([np.array(f) for f in raw[0]])
    else:
        raw = raw[0]
    return raw  # (T, H, W, 3) float32 in [0,1]


def run_videocrafter2(prompt: str, frame0_path: Path, device: torch.device) -> np.ndarray:
    del prompt, frame0_path, device  # placeholder — 아래 구현 연결 시 제거
    # VideoCrafter2는 표준 diffusers 파이프라인 미지원
    # 공식 repo: https://github.com/AILab-CVC/VideoCrafter
    # lvdm 기반 커스텀 로드 코드를 여기에 연결하세요
    raise NotImplementedError("VideoCrafter2 로드 코드를 연결해주세요")


def run_cogvideox_sdedit(prompt: str, frame0_path: Path, device: torch.device) -> np.ndarray:
    """CogVideoX-5b T2V SDEdit: encode SVG frame0 → add noise at t=300 → denoise."""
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

    # ── Text embeddings ──────────────────────────────────────────────────────
    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt,
        negative_prompt="",
        do_classifier_free_guidance=True,
        num_videos_per_prompt=1,
        device=device,
        dtype=torch.bfloat16,
    )
    text_embeddings = torch.cat([negative_prompt_embeds, prompt_embeds])  # (2, seq_len, dim)

    # ── SVG frame0 → 3D VAE latent ───────────────────────────────────────────
    # CogVideoX 기본 해상도 480×480, 3D VAE 입력: (B, C, F, H, W)
    H, W = 480, 480
    frame0_pil = Image.open(str(frame0_path)).convert("RGB").resize((W, H))
    frame0_tensor = (
        torch.tensor(np.array(frame0_pil), dtype=torch.bfloat16).to(device) / 255.0 * 2.0 - 1.0
    ).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # (1, 3, 1, H, W)

    pipe.vae = pipe.vae.to(device)
    with torch.no_grad():
        latent_bcfhw = (
            pipe.vae.encode(frame0_tensor).latent_dist.sample()
            * pipe.vae.config.scaling_factor
        )  # (1, C, 1, h, w)  — VAE 출력은 (B, C, F, H, W)

    # Pipeline 내부 형식 (B, F, C, H, W) 로 변환 후 단일 프레임 추출
    latent_2d = latent_bcfhw.permute(0, 2, 1, 3, 4)[:, 0]  # (1, C, h, w)
    print(f"  single frame latent shape: {latent_2d.shape}")

    # ── 프레임별 noise 추가: 균일 t=300 ─────────────────────────────────────
    # T_LATENT: 49 pixel frames → temporal stride 4 → 1 + (49-1)//4 = 13 latent frames
    T_LATENT = 13
    t_start  = 300
    timestep = torch.tensor([t_start], device=device)

    frames_latent = []
    for _ in range(T_LATENT):
        noisy = pipe.scheduler.add_noise(latent_2d, torch.randn_like(latent_2d), timestep)
        frames_latent.append(noisy)
    latents = torch.stack(frames_latent, dim=1)  # (1, T_LATENT, C, h, w) — pipeline 형식

    # ── Rotary positional embeddings (모델 설정에 따라 선택적) ──────────────
    image_rotary_emb = None
    if (hasattr(pipe, '_prepare_rotary_positional_embeddings')
            and getattr(pipe.transformer.config, 'use_rotary_positional_embeddings', False)):
        try:
            image_rotary_emb = pipe._prepare_rotary_positional_embeddings(H, W, T_LATENT, device)
        except Exception as e:
            print(f"  rotary emb skipped: {e}")

    # ── Custom denoising loop ────────────────────────────────────────────────
    pipe.scheduler.set_timesteps(50, device=device)
    timesteps = [t for t in pipe.scheduler.timesteps if t <= t_start]
    guidance_scale = 6.0

    pipe.transformer = pipe.transformer.to(device)
    with torch.no_grad():
        for t in timesteps:
            latent_model_input = torch.cat([latents] * 2)  # (2, T_LATENT, C, h, w)
            latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

            kwargs = dict(
                hidden_states=latent_model_input,
                encoder_hidden_states=text_embeddings.to(device),
                timestep=t,
                return_dict=False,
            )
            if image_rotary_emb is not None:
                kwargs['image_rotary_emb'] = image_rotary_emb

            noise_pred = pipe.transformer(**kwargs)[0]  # (2, T_LATENT, C, h, w)

            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

    print(f"  latent min/max: {latents.min().item():.3f} / {latents.max().item():.3f}")

    # ── VAE decode ───────────────────────────────────────────────────────────
    # (B, F, C, h, w) → permute to (B, C, F, h, w) → 3D VAE decode → (B, 3, T, H, W)
    pipe.vae = pipe.vae.to(device)
    with torch.no_grad():
        latents_decode = latents.permute(0, 2, 1, 3, 4) / pipe.vae.config.scaling_factor
        frames_decoded = pipe.vae.decode(latents_decode).sample  # (1, 3, T, H, W)
        frames_decoded = (frames_decoded / 2 + 0.5).clamp(0, 1)

    print(f"  frames min/max: {frames_decoded.min().item():.3f} / {frames_decoded.max().item():.3f}")
    return frames_decoded[0].permute(1, 2, 3, 0).cpu().float().numpy()  # (T, H, W, 3)


MODEL_RUNNERS = {
    "modelscope":      run_modelscope,
    "cogvideox":       run_cogvideox,
    "videocrafter2":   run_videocrafter2,
    "cogvideox_sdedit": run_cogvideox_sdedit,
}


# ── Utilities ─────────────────────────────────────────────────────────────────
def to_uint8(frames: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) float[0,1] 또는 uint8 → uint8"""
    if frames.dtype != np.uint8:
        frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    return frames


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    """(T, H, W, 3) → canvas_size로 리사이즈 (필요 시에만)"""
    if frames.shape[1] == size and frames.shape[2] == size:
        return frames
    from PIL import Image
    return np.stack([
        np.array(Image.fromarray(f).resize((size, size)))
        for f in frames
    ])


# ── Step 1: SVG 첫 프레임 PNG 추출 ────────────────────────────────────────────
def extract_svg_frames():
    import pydiffvg
    import imageio
    from scene_configs import make_smoke, make_campfire, make_balloon

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    makers = {
        "smoke":    make_smoke,
        "campfire": make_campfire,
        "balloon":  make_balloon,
    }

    for exp_name, make_fn in makers.items():
        out_path = FRAMES_DIR / f"{exp_name}_frame0.png"
        if out_path.exists():
            print(f"[frames] {out_path.name} already exists, skipping")
            continue

        try:
            scene        = make_fn(device)
            W = H        = CFG.canvas_size
            scene_args   = pydiffvg.RenderFunction.serialize_scene(
                W, H, scene.base_shapes, scene.shape_groups
            )
            img          = pydiffvg.RenderFunction.apply(W, H, 2, 2, 0, None, *scene_args)

            alpha      = img[..., 3:4]
            composited = img[..., :3] * alpha + (1 - alpha)  # 흰색 배경 합성
            frame_np   = (composited.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)

            imageio.imwrite(str(out_path), frame_np)
            print(f"[frames] saved {out_path}")

            # 256x256 버전도 저장 (ModelScope SDEdit용)
            out_path_256 = FRAMES_DIR / f"{exp_name}_frame0_256.png"
            scene_args_256 = pydiffvg.RenderFunction.serialize_scene(256, 256, scene.base_shapes, scene.shape_groups)
            img_256 = pydiffvg.RenderFunction.apply(256, 256, 2, 2, 0, None, *scene_args_256)
            alpha_256 = img_256[..., 3:4]
            comp_256  = img_256[..., :3] * alpha_256 + (1 - alpha_256)
            frame_np_256 = (comp_256.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
            imageio.imwrite(str(out_path_256), frame_np_256)
            print(f"[frames] saved {out_path_256}")
        except Exception as e:
            print(f"[frames] {exp_name} 추출 실패: {e}")


# ── Step 3: 단일 inference (subprocess 격리용) ────────────────────────────────
def run_single_inference(model_name: str, exp_name: str):
    import imageio

    tag       = f"[{model_name:<12}| {exp_name}]"
    out_dir   = CFG.base_dir / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path  = out_dir / f"{exp_name}.gif"
    prompt    = PROMPTS[exp_name]
    frame0    = FRAMES_DIR / f"{exp_name}_frame0.png"
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(CFG.seed)
    print(f"{tag} inference 시작...")

    runner = MODEL_RUNNERS.get(model_name)
    if runner is None:
        print(f"{tag} [SKIP] 알 수 없는 모델")
        return

    try:
        frames_np = runner(prompt, frame0, device)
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


# ── Step 4: CLIP Score ────────────────────────────────────────────────────────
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
                    "frame7":     f"{scores[-1]:.4f}",
                    "mean":       f"{np.mean(scores):.4f}",
                }
                rows.append(row)
                print(f"[CLIP] {model_name:<12} | {exp_name:<10} | "
                      f"f0={scores[0]:.4f}  f7={scores[-1]:.4f}  mean={np.mean(scores):.4f}")
            except Exception as e:
                print(f"[CLIP] {model_name}/{exp_name} 실패: {e}")

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["model", "experiment", "frame0", "frame7", "mean"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[CLIP] 결과 저장: {csv_path}")
    print(f"\n{'model':<14} {'experiment':<12} {'frame0':>8} {'frame7':>8} {'mean':>8}")
    print("-" * 56)
    for r in rows:
        print(f"{r['model']:<14} {r['experiment']:<12} {r['frame0']:>8} {r['frame7']:>8} {r['mean']:>8}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SVG 기반 비디오 모델 비교 실험")
    parser.add_argument('--model', default='all', choices=ALL_MODELS + ['all'])
    parser.add_argument('--exp',   default='all', choices=ALL_EXPS   + ['all'])
    parser.add_argument('--clip',  action='store_true', help="CLIP score 계산 및 저장")
    parser.add_argument('--_run_single', nargs=2, metavar=('MODEL', 'EXP'),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._run_single:
        run_single_inference(*args._run_single)
        return

    models = ALL_MODELS if args.model == 'all' else [args.model]
    exps   = ALL_EXPS   if args.exp   == 'all' else [args.exp]

    extract_svg_frames()

    for model_name in models:
        for exp_name in exps:
            out_path = CFG.base_dir / model_name / f"{exp_name}.gif"
            if out_path.exists():
                print(f"[{model_name} | {exp_name}] 이미 존재, skip")
                continue

            print(f"[{model_name} | {exp_name}] subprocess 실행...")
            result = subprocess.run(
                [sys.executable, __file__, '--_run_single', model_name, exp_name],
                capture_output=False,
            )
            if result.returncode != 0:
                print(f"[{model_name} | {exp_name}] ⚠ 실패 (exit code {result.returncode})")

    if args.clip:
        compute_clip_scores(models, exps)


if __name__ == '__main__':
    main()
