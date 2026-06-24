"""
Qwen model loader and inference module.
Loads Qwen model with safe cache path management.
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Server safety: personal cache for new downloads ──
DEFAULT_CACHE_DIR = "/mnt/8TB_1/jiu/hf_cache"

# Shared cache (read-only, DO NOT write/delete)
SHARED_CACHE_DIR = "/home/aiv-au/.cache/huggingface/hub"

# Allowed read-only cache paths (for pre-downloaded models)
ALLOWED_CACHE_DIRS = [
    "/mnt/8TB_1/jiu/",
    SHARED_CACHE_DIR,
]


def load_model(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    cache_dir: str = DEFAULT_CACHE_DIR,
    load_in_4bit: bool = False,
):
    """Load Qwen model and tokenizer with safe cache path.

    Args:
        model_name: HuggingFace model identifier.
        cache_dir: Cache directory for model weights.
        load_in_4bit: Use 4-bit quantization to reduce VRAM (needs bitsandbytes).
    """
    # Safety check: only allow known safe paths
    assert any(allowed in cache_dir for allowed in ALLOWED_CACHE_DIRS), \
        f"Cache dir not in allowed list, got: {cache_dir}"

    # New downloads always go to personal cache
    os.environ["HF_HOME"] = DEFAULT_CACHE_DIR
    os.environ["TRANSFORMERS_CACHE"] = DEFAULT_CACHE_DIR
    os.environ["HF_DATASETS_CACHE"] = DEFAULT_CACHE_DIR

    os.makedirs(DEFAULT_CACHE_DIR, exist_ok=True)

    print(f"[model_loader] Loading tokenizer: {model_name}")
    print(f"[model_loader] Cache dir: {cache_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    load_kwargs = dict(
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    print(f"[model_loader] Loading model: {model_name} (4bit={load_in_4bit})")
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    device_info = getattr(model, "hf_device_map", None) or str(next(model.parameters()).device)
    print(f"[model_loader] Model loaded. Device: {device_info}")
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 8192,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Generate a response using Qwen chat template.

    Args:
        model: Loaded Qwen model.
        tokenizer: Loaded tokenizer.
        system_prompt: System-level instruction.
        user_prompt: User-level prompt.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.

    Returns:
        Generated text (assistant response only).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    # Strip input tokens to get only the generated response
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return response
