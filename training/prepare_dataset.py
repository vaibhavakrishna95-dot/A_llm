"""Prepare train/validation JSONL chat splits for LoRA fine-tuning."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DEFAULT_SYSTEM_PROMPT = (
    "You are the official AI Campus Assistant for Amity University Bengaluru. "
    "Provide accurate, concise, and helpful answers about programs, admissions, "
    "campus facilities, scholarships, and student life."
)


def load_qa_records(input_path: Path) -> list[dict[str, str]]:
    """Load and validate instruction-tuning records from a JSONL file."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    records: list[dict[str, str]] = []
    for line_no, raw in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "instruction" not in obj or "output" not in obj:
            raise ValueError(f"Line {line_no} missing 'instruction' or 'output'.")
        records.append(
            {
                "instruction": str(obj["instruction"]).strip(),
                "input": str(obj.get("input", "")).strip(),
                "output": str(obj["output"]).strip(),
                "category": str(obj.get("category", "general")).strip(),
            }
        )
    return records


def to_chat_sample(record: dict[str, str], system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> dict[str, object]:
    """Convert an Alpaca-style Q&A record into conversational `messages` format."""
    user_text = record["instruction"]
    if record["input"]:
        user_text = f"{user_text}\n\nContext: {record['input']}"
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": record["output"]},
        ],
        "category": record["category"],
    }


def prepare_splits(
    input_path: Path,
    output_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[Path, Path, int, int]:
    """Shuffle records and write `train.jsonl` and `val.jsonl` to `output_dir`."""
    records = load_qa_records(input_path)
    rng = random.Random(seed)
    rng.shuffle(records)

    val_count = max(1, int(round(len(records) * val_ratio))) if len(records) > 1 else 0
    val_records = records[:val_count]
    train_records = records[val_count:]

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    train_path.write_text(
        "\n".join(json.dumps(to_chat_sample(r), ensure_ascii=False) for r in train_records) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(to_chat_sample(r), ensure_ascii=False) for r in val_records) + "\n",
        encoding="utf-8",
    )
    return train_path, val_path, len(train_records), len(val_records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val splits for College LLM LoRA.")
    parser.add_argument("--input", type=Path, default=Path("data/finetune/amity_qa.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/finetune/splits"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path, val_path, n_train, n_val = prepare_splits(
        input_path=args.input,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Prepared dataset splits: train={n_train} ({train_path}), val={n_val} ({val_path})")


if __name__ == "__main__":
    main()
