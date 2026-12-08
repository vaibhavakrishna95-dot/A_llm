"""QLoRA / LoRA fine-tuning script for open-weight College LLM adapters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate_splits(train_file: Path, val_file: Path) -> tuple[int, int]:
    """Validate that train/val JSONL files exist and follow the chat schema."""
    counts: list[int] = []
    for path in (train_file, val_file):
        if not path.exists():
            raise FileNotFoundError(
                f"Split file not found: {path}. Run `python training/prepare_dataset.py` first."
            )
        rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            data = json.loads(row)
            if "messages" not in data or len(data["messages"]) < 2:
                raise ValueError(f"Invalid chat row in {path}: missing 'messages'.")
        counts.append(len(rows))
    return counts[0], counts[1]


def run_training(args: argparse.Namespace) -> None:
    """Execute SFTTrainer LoRA fine-tuning (requires GPU + `requirements-train.txt`)."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    use_qlora = torch.cuda.is_available() and not args.no_4bit
    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if use_qlora
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.val_file)},
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved LoRA adapter to {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a College LLM with LoRA/QLoRA.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-file", type=Path, default=Path("data/finetune/splits/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/finetune/splits/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/amity-lora"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit QLoRA quantization.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset splits and print training configuration without loading model weights.",
    )
    args = parser.parse_args()

    n_train, n_val = validate_splits(args.train_file, args.val_file)
    print(f"Validated splits: train={n_train}, val={n_val}")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "model_name": args.model_name,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.lr,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "output_dir": str(args.output_dir),
                },
                indent=2,
            )
        )
        return

    run_training(args)


if __name__ == "__main__":
    main()
