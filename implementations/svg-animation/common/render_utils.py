# DiffVG 렌더링 + GIF 저장 + T2V 텍스트 임베딩 공용 유틸.
#
# 원래 여러 학습/실험 스크립트(01_feasibility_probes, 02_legacy_delta_pipeline,
# 03_core_mlp_pipeline)에 거의 동일한 코드가 각각 재정의되어 있던 것을 통합한 파일.
#
# 텍스트 임베딩 함수는 두 가지 호출 패턴이 있어 둘 다 남겨뒀다:
#   get_text_embeddings: prompt+빈 문자열을 한 번에 인코딩해 (2,77,768) [uncond,cond] 페어로 반환
#                        → CFG를 배치 축(batch=2)으로 한 번에 처리하는 스크립트용
#   encode_text:         prompt 하나만 인코딩해 (1,77,768) 반환
#                        → uncond/cond/neg를 각각 별도 UNet forward로 처리하는 스크립트용
import numpy as np
import torch
import pydiffvg
import imageio


def render_frame(shapes, shape_groups, canvas_size: int = 512, seed: int = 0) -> torch.Tensor:
    """Returns (3, H, W) float32 tensor in [0, 1]."""
    W = H = canvas_size
    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, shape_groups)
    img = pydiffvg.RenderFunction.apply(W, H, 2, 2, seed, None, *scene_args)
    return img[..., :3].permute(2, 0, 1)


def save_gif(frames_tensor: torch.Tensor, path: str, fps: int = 8):
    """Save (T, 3, H, W) float32 [0,1] tensor as GIF."""
    frames_np = (
        frames_tensor.detach().cpu().clamp(0, 1)
        .permute(0, 2, 3, 1).numpy() * 255
    ).astype(np.uint8)
    imageio.mimsave(path, frames_np, fps=fps)


def get_text_embeddings(pipe, prompt: str, device) -> torch.Tensor:
    """Returns (2, 77, 768) tensor: [uncond_embedding, cond_embedding]"""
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


def encode_text(pipe, prompt: str, device) -> torch.Tensor:
    """Returns (1, 77, 768) tensor for a single prompt (uncond/cond/neg를 개별 호출)."""
    tokens = pipe.tokenizer(
        [prompt],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        return pipe.text_encoder(tokens.input_ids.to(device))[0]
