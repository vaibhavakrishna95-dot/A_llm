"""Tests for fine-tuning dataset preparation and schema validation."""

from pathlib import Path

from training.prepare_dataset import load_qa_records, prepare_splits
from training.finetune_lora import validate_splits

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "finetune" / "amity_qa.jsonl"


def test_qa_dataset_is_valid() -> None:
    records = load_qa_records(DATASET)
    assert len(records) >= 20
    assert all(r["instruction"] and r["output"] for r in records)


def test_prepare_and_validate_splits(tmp_path: Path) -> None:
    train_path, val_path, n_train, n_val = prepare_splits(
        input_path=DATASET,
        output_dir=tmp_path,
        val_ratio=0.2,
        seed=42,
    )
    assert n_train > 0 and n_val > 0
    vt, vv = validate_splits(train_path, val_path)
    assert vt == n_train
    assert vv == n_val
