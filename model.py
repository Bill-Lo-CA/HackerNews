# ── Quick start: run Mistral-7B-Instruct (or swap in any HF chat model) ─────────
# (Brand new venv? Install once:)
# python -m pip install --upgrade "transformers>=4.41" accelerate safetensors bitsandbytes torch
# If you need a specific CUDA wheel for torch, see https://pytorch.org for the right --index-url.
# Also make sure you've accepted the model license on Hugging Face if required.

from typing import List, Dict
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
)

import importlib

import warnings
warnings.filterwarnings("ignore")
# Choose any instruction-tuned chat model here:
#   "mistralai/Mistral-7B-Instruct-v0.3"
#   "meta-llama/Meta-Llama-3-8B-Instruct" (license-gated)
#   "Qwen/Qwen2.5-7B-Instruct"
#   "google/gemma-2-9b-it" (larger)
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

DT = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
ATTN_IMPL = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"

def build_pipe(model_id: str = MODEL_ID):
    """
    Builds a text-generation pipeline that:
      • loads the model in 4-bit NF4 (fits ~8GB GPUs) using bitsandbytes
      • auto-places weights on GPU/CPU as needed
      • works for any chat-tuned HF model that provides a chat template
    Swap model_id to try other models.
    """
    # 4-bit quantization for small VRAM GPUs (e.g., RTX 4060 8GB)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=DT,  # bfloat16 also works on newer GPUs
    )

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    # Some tokenizers don't have pad_token; set it to eos to avoid warnings.
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",                # places layers across GPU/CPU automatically
        quantization_config=bnb_cfg,      # 4-bit loading
        dtype=DT,                         # compute dtype
        attn_implementation=ATTN_IMPL,    # uses FA2 if available
    )

    return pipeline(
        task="text-generation",
        model=model,
        tokenizer=tok,
        # With chat templates we usually want only the completion back:
        return_full_text=False,
    )

def chat_once(
    pipe,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> str:
    """
    Simple chat helper that:
      • applies the model's chat template
      • generates a completion
      • returns only the assistant's reply text
    'messages' is a list of {"role": "...", "content": "..."} dicts.
    """
    tok = pipe.tokenizer
    # Convert structured chat into a single string per the model's template:
    prompt = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Generate
    out = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )[0]["generated_text"]

    # Many pipelines already strip the prompt when return_full_text=False,
    # but to be robust, if the output still contains the prompt, drop it:
    if out.startswith(prompt):
        out = out[len(prompt):]

    return out.strip()

if __name__ == "__main__":
    pipe = build_pipe(MODEL_ID)
    print(f"Loaded: {MODEL_ID}  (attn_impl={ATTN_IMPL}, dtype={DT})")
    print("Type your question (or 'exit' to quit). Context is preserved across turns.")

    history: List[Dict[str, str]] = [{"role": "system", "content": "You are a concise assistant."}]

    while True:
        try:
            q = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", ":q"}:
            print("bye!")
            break

        history.append({"role": "user", "content": q})
        a = chat_once(pipe, history)
        print("A>", a)
        history.append({"role": "assistant", "content": a})
