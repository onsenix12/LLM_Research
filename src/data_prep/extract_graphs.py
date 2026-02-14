#!/usr/bin/env python3
"""
Phase 2: Graph Extraction (Joern).
Reads processed JSONL, extracts CPG graphs via Joern, writes JSON per sample.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from tqdm import tqdm

# -----------------------------------------------------------------------------
# Setup Paths
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

INPUT_FILES = [
    PROJECT_ROOT / "data" / "processed" / "train.jsonl",
    PROJECT_ROOT / "data" / "processed" / "val.jsonl",
    PROJECT_ROOT / "data" / "processed" / "test.jsonl",
]
OUTPUT_DIRS = [
    PROJECT_ROOT / "data" / "graphs" / "train",
    PROJECT_ROOT / "data" / "graphs" / "val",
    PROJECT_ROOT / "data" / "graphs" / "test",
]

JOERN_PARSE = PROJECT_ROOT / "joern-cli" / "joern-parse"
JOERN_EXPORT = PROJECT_ROOT / "joern-cli" / "joern-export"

# Test mode: stop after this many files per split
LIMIT = 20


def process_file(code_string: str, file_id: str, output_dir: Path) -> bool:
    """
    Run Joern parse + export on one code snippet; save JSON to output_dir/file_id.json.
    Returns True on success, False on failure.
    """
    with tempfile.TemporaryDirectory(prefix="joern_", dir=PROJECT_ROOT) as tmpdir:
        tmp = Path(tmpdir)
        temp_py = tmp / f"temp_{file_id}.py"
        temp_py.write_text(code_string, encoding="utf-8")

        cpg_bin = tmp / "cpg.bin"
        export_dir = tmp / "temp_export_dir"

        # joern-parse: produce cpg.bin (use pythonsrc for Python frontend)
        parse_cmd = [
            str(JOERN_PARSE),
            "--language", "pythonsrc",
            "--output", str(cpg_bin),
            str(temp_py),
        ]
        try:
            subprocess.run(
                parse_cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            return False

        # joern-export: cpg14 -> dot (cpg14+graphson not supported; use cpg+graphson for JSON)
        export_cmd = [
            str(JOERN_EXPORT),
            "--repr", "cpg14",
            "--out", str(export_dir),
            str(cpg_bin),
        ]
        try:
            subprocess.run(
                export_cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return False

        if not export_dir.exists():
            return False

        # Find exported file(s): cpg14 produces .dot files; gather into one JSON
        out_json = output_dir / f"{file_id}.json"
        all_files = list(export_dir.rglob("*"))
        dot_files = [p for p in all_files if p.is_file() and p.suffix == ".dot"]
        json_files = [p for p in all_files if p.is_file() and p.suffix == ".json"]
        if dot_files:
            # Merge dot file contents into a single JSON object
            graphs = []
            for p in sorted(dot_files):
                graphs.append({"name": p.stem, "dot": p.read_text(encoding="utf-8")})
            out_json.write_text(json.dumps({"graphs": graphs}, indent=1), encoding="utf-8")
        elif json_files:
            # Single or multiple JSON exports (e.g. from other repr)
            contents = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
            single = contents[0] if len(contents) == 1 else {"exports": contents}
            out_json.write_text(json.dumps(single, indent=1), encoding="utf-8")
        else:
            return False

    return True


def main():
    for out_dir in OUTPUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)

    for input_path, output_dir in zip(INPUT_FILES, OUTPUT_DIRS):
        if not input_path.exists():
            print(f"Skip (missing): {input_path}")
            continue

        split_name = output_dir.name
        lines = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    lines.append(line)

        to_process = lines[:LIMIT]
        if len(lines) > LIMIT:
            print(f"Skipping remaining files (Test Mode)")
        processed = 0
        print(f"\n--- {split_name} ---")

        for i, line in enumerate(tqdm(to_process, desc=split_name)):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            code = obj.get("code") or obj.get("cleaned_code") or ""
            if not code.strip():
                continue

            file_id = str(i)
            if process_file(code, file_id, output_dir):
                processed += 1

        print(f"  Written {processed} graphs to {output_dir}")


if __name__ == "__main__":
    main()
