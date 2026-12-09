"""Local optical RGB VQA and captioning using author-released TinyRS weights."""
from functools import lru_cache
from pathlib import Path

from PIL import Image

from app.services.eurosat_adaptation import checksum

REVISION = "cc3c15bb320ea27079db250c95d1867e6819a14d"
WEIGHTS_SHA256 = "9bd7628f6f4f713c80b42ed11cc0ee53a6bac85106d54520b116b784da33bf8d"
TOKEN_LIMITS = {"vqa": 24, "caption": 64}


@lru_cache(maxsize=2)
def _load(checkpoint: Path, device: str = "cpu"):
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    weights = checkpoint / "model.safetensors"
    if not weights.is_file() or checksum(weights) != WEIGHTS_SHA256:
        raise ValueError("TinyRS requires the pinned, checksum-verified author checkpoint.")
    dtype = torch.float16 if device.startswith("cuda") else torch.bfloat16
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        attn_implementation="sdpa",
    ).eval().to(device)
    processor = AutoProcessor.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, max_pixels=256 * 28 * 28,
    )
    processor.tokenizer.padding_side = "left"
    return model, processor


def predict(image_path: Path, checkpoint: Path, task: str, question: str, device: str = "cpu") -> dict:
    with Image.open(image_path) as source:
        if source.mode not in {"RGB", "RGBA"}:
            raise ValueError("TinyRS requires an optical RGB image.")
        image = source.convert("RGB")
    result = predict_image(checkpoint, task, image, question, device=device)
    if not result["answer"]:
        raise RuntimeError("TinyRS did not return a usable response.")
    return result


def predict_image(checkpoint: Path, task: str, image: Image.Image, question: str, device: str = "cpu") -> dict:
    import torch

    if task not in TOKEN_LIMITS:
        raise ValueError("TinyRS supports the vqa and caption tasks.")
    if image.mode != "RGB" or (task == "vqa" and not question.strip()):
        raise ValueError("TinyRS requires an optical RGB image and a question for VQA.")
    model, processor = _load(checkpoint.resolve(), device)
    instruction = (
        f"Answer briefly using the satellite image. If the answer is not visible, say so.\n{question.strip()}"
        if task == "vqa" else "Describe the major land cover and objects visible in this satellite image."
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
    max_new_tokens = TOKEN_LIMITS[task]
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    completion = generated[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(completion, skip_special_tokens=True)[0].strip()
    eos = model.generation_config.eos_token_id
    stop_tokens = {eos} if isinstance(eos, int) else set(eos or ())
    tokens = completion[0].tolist()
    token_limit_reached = len(tokens) == max_new_tokens and not stop_tokens.intersection(tokens)
    if task == "caption" and token_limit_reached:
        sentence_end = max(answer.rfind("."), answer.rfind("!"), answer.rfind("?"))
        if sentence_end >= 0:
            answer = answer[:sentence_end + 1]
    return {
        "model": "TinyRS Qwen2-VL-2B", "checkpoint_revision": REVISION,
        "checkpoint_sha256": WEIGHTS_SHA256, "task": task, "answer": answer,
        "token_limit_reached": token_limit_reached,
        "parameters": {"device": device, "max_new_tokens": max_new_tokens, "do_sample": False},
        "confidence": None,
    }
