import argparse, os
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import DPOTrainer

# Optional LoRA
try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False


def load_jsonl_dataset(path: str):
    """
    Load a JSON/JSONL file with columns: prompt, chosen, rejected.
    Extra columns (e.g., source_group, villager_id) are allowed and ignored by DPO.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in {".jsonl", ".json"}:
        raise ValueError(f"Unsupported dataset file extension: {ext}")
    ds = load_dataset("json", data_files=path, split="train")
    required = {"prompt", "chosen", "rejected"}
    missing = required - set(ds.column_names)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return ds


def maybe_quantize():
    """Return BitsAndBytesConfig or None based on env flags."""
    use_4bit = os.environ.get("DPO_USE_4BIT", "false").lower() == "true"
    if not use_4bit:
        return None
    compute_dtype = (
        torch.bfloat16
        if os.environ.get("DPO_BNB_DTYPE", "bf16").lower() == "bf16"
        else torch.float16
    )
    quant_type = os.environ.get("DPO_BNB_QUANT", "nf4")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=quant_type,
    )


def build_model_and_tokenizer(
    model_name: str, use_4bit_cfg: Optional[BitsAndBytesConfig], bf16: bool
):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kwargs = {}
    if use_4bit_cfg is not None:
        kwargs.update(dict(quantization_config=use_4bit_cfg, device_map="auto"))
    else:
        # Fix deprecation warning: use 'dtype' instead of 'torch_dtype'
        kwargs.update(dict(dtype=torch.bfloat16 if bf16 else None))

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model, tok


def maybe_apply_lora(model, use_lora: bool, r: int, alpha: int, dropout: float):
    if not use_lora:
        return model
    if not PEFT_AVAILABLE:
        raise RuntimeError("PEFT/LoRA not available. Install `peft` or disable --use_lora.")
    # Common target modules for LLaMA/Mistral; adjust for other archs if needed
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    return get_peft_model(model, lora_cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True, help="JSON/JSONL with prompt, chosen, rejected.")
    p.add_argument("--model_name_or_path", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--ref_model_name_or_path", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="outputs/dpo")
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    # LoRA
    p.add_argument("--use_lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    args = p.parse_args()

    ds = load_jsonl_dataset(args.dataset)

    use_4bit_cfg = maybe_quantize()
    model, tokenizer = build_model_and_tokenizer(args.model_name_or_path, use_4bit_cfg, args.bf16)
    model = maybe_apply_lora(model, args.use_lora, args.lora_r, args.lora_alpha, args.lora_dropout)

    # Reference model (frozen); if None, clone policy weights as ref
    ref_model_name = args.ref_model_name_or_path or args.model_name_or_path
    ref_quant = None if use_4bit_cfg is None else use_4bit_cfg
    ref_model, _ = build_model_and_tokenizer(ref_model_name, ref_quant, args.bf16)

    from trl import DPOTrainer, DPOConfig

    dpo_args = DPOConfig(
        # core IO
        output_dir=args.output_dir,
        # REMOVED: model_name_or_path - DPOConfig doesn't accept this parameter
        # train schedule
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        bf16=args.bf16,
        report_to=["none"],

        # DPO specifics
        beta=0.1,
        max_length=1024,
        max_prompt_length=512,
    )

    model_name = 'meta-llama/Meta-Llama-3-8B-Instruct'
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f'using model: {model_name}')
    trainer = DPOTrainer(
        model= model,
        #ref_model=#ref_model,
        args=dpo_args,
        train_dataset=ds,
    )
    
    # Set tokenizer after initialization if needed
    if not hasattr(trainer, 'tokenizer') or trainer.tokenizer is None:
        trainer.tokenizer = tokenizer

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Training complete. Model saved to:", args.output_dir)


if __name__ == "__main__":
    main()