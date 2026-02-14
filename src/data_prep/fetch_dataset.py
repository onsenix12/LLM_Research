"""
Phase 1: Data Acquisition — stream CoDET-M4, filter by language/label, balance and split.
Uses Hugging Face datasets with streaming=True for memory safety.
"""

from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TARGET_CLASSES = [
    "human",
    "gpt",
    "llama3.1",
    "nxcode",
    "codellama",
    "qwen1.5",
]
SAMPLES_PER_CLASS = 1_000
TOTAL_SAMPLES = len(TARGET_CLASSES) * SAMPLES_PER_CLASS  # 6_000
TARGET_LANGUAGE = "Python"

# Split ratios: Train 70%, Val 10%, Test 20%
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
RANDOM_STATE = 42

# CoDET-M4 uses "model" for generator/class and "language" for prog language
LABEL_COL_CANDIDATES = ("model", "label", "generator", "source")
LANGUAGE_COL_CANDIDATES = ("language", "lang", "programming_language")


def _detect_columns(example: dict) -> tuple[str, str]:
    """Detect label and language column names from a dataset example."""
    label_col = next((c for c in LABEL_COL_CANDIDATES if c in example), "label")
    lang_col = next((c for c in LANGUAGE_COL_CANDIDATES if c in example), "language")
    return label_col, lang_col


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Normalize target class names for matching (dataset may use different casing/spacing)
    target_set = {c.strip().lower(): c for c in TARGET_CLASSES}
    # We'll match on normalized label; store display name for final dataframe
    class_counts = {c: 0 for c in TARGET_CLASSES}
    collected = {c: [] for c in TARGET_CLASSES}

    # CoDET-M4: https://huggingface.co/datasets/DaniilOr/CoDET-M4
    # Schema: code, language, model (generator), split, target, source, features, cleaned_code
    dataset_id = "DaniilOr/CoDET-M4"
    print(f"Loading {dataset_id} (streaming=True)...")
    try:
        dataset = load_dataset(
            dataset_id,
            split="train",
            streaming=True,
        )
    except Exception as e:
        if "doesn't exist" in str(e) or "DatasetNotFoundError" in type(e).__name__:
            raise RuntimeError(
                f"Dataset {dataset_id!r} was not found on the Hugging Face Hub. "
                "The CoDET-M4 dataset may not be published yet or may use a different repo name. "
                "Check https://huggingface.co/datasets?search=codet or the paper authors for the correct dataset ID."
            ) from e
        raise

    label_col: str | None = None
    language_col: str | None = None

    def label_matches(example: dict) -> bool:
        raw_label = example.get(label_col) if label_col else None
        # Strictly ignore any row where label is None
        if raw_label is None:
            return False
        norm = str(raw_label).strip().lower()
        return norm in target_set

    def language_matches(example: dict) -> bool:
        raw = example.get(language_col) if language_col else None
        if raw is None:
            return False
        return str(raw).strip().lower() == TARGET_LANGUAGE.lower()

    done = 0
    for example in dataset:
        if done >= TOTAL_SAMPLES:
            break
        if label_col is None:
            label_col, language_col = _detect_columns(example)
            print(f"  Using columns: label={label_col!r}, language={language_col!r}")
        # Strictly ignore any row where label is None
        if example.get(label_col) is None:
            continue
        if not language_matches(example):
            continue
        if not label_matches(example):
            continue
        raw_label = str(example.get(label_col, "")).strip().lower()
        display_class = target_set.get(raw_label)
        if display_class is None:
            continue
        if class_counts[display_class] >= SAMPLES_PER_CLASS:
            continue
        # Store with a consistent class name for stratified split
        record = dict(example)
        record["class"] = display_class
        class_counts[display_class] += 1
        collected[display_class].append(record)
        n = class_counts[display_class]
        if n % 100 == 0 or n == SAMPLES_PER_CLASS:
            print(f"  Collected {n}/{SAMPLES_PER_CLASS} for {display_class}...")
        done = sum(class_counts.values())

    # Build balanced list preserving order (class by class)
    rows = []
    for c in TARGET_CLASSES:
        rows.extend(collected[c])
    df = pd.DataFrame(rows)

    if len(df) < TOTAL_SAMPLES:
        print(
            f"Warning: collected {len(df)}/{TOTAL_SAMPLES} samples. Proceeding with available data."
        )

    # Stratified split: first 20% test, then 10% of total from rest = val, rest = train
    stratify_col = "class" if "class" in df.columns else (label_col or "label")
    train_val, test = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=RANDOM_STATE,
        stratify=df[stratify_col],
    )
    val_ratio_relative = VAL_RATIO / (1 - TEST_RATIO)  # 0.10/0.80
    train, val = train_test_split(
        train_val,
        test_size=val_ratio_relative,
        random_state=RANDOM_STATE,
        stratify=train_val[stratify_col],
    )

    def to_jsonl(frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_json(path, orient="records", lines=True, force_ascii=False)

    to_jsonl(train, OUTPUT_DIR / "train.jsonl")
    to_jsonl(val, OUTPUT_DIR / "val.jsonl")
    to_jsonl(test, OUTPUT_DIR / "test.jsonl")

    # Summary table
    summary = []
    count_col = "class" if "class" in df.columns else (label_col or "label")
    for split_name, frame in [("Train", train), ("Val", val), ("Test", test)]:
        counts = frame[count_col].value_counts().reindex(TARGET_CLASSES, fill_value=0)
        summary.append({"Split": split_name, **counts.to_dict()})
    summary_df = pd.DataFrame(summary).set_index("Split")
    total_row = summary_df.sum(axis=0)
    total_row.name = "Total"
    summary_df = pd.concat([summary_df, total_row.to_frame().T])
    print("\nFinal summary (counts per class per split):")
    print(summary_df.to_string())
    print(f"\nSaved: {OUTPUT_DIR / 'train.jsonl'}, {OUTPUT_DIR / 'val.jsonl'}, {OUTPUT_DIR / 'test.jsonl'}")


if __name__ == "__main__":
    main()
