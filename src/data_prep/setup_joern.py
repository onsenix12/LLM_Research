#!/usr/bin/env python3
"""
Phase 2: Graph Extraction (Joern) - Setup script.
Downloads and prepares the Joern CLI if not already present.
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

# Project root: one level up from src/data_prep
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
JOERN_DIR = PROJECT_ROOT / "joern-cli"
JOERN_ZIP = PROJECT_ROOT / "joern-cli.zip"
DOWNLOAD_URL = "https://github.com/joernio/joern/releases/latest/download/joern-cli.zip"


def ensure_requests():
    """Install requests if not available."""
    try:
        import requests  # noqa: F401
    except ImportError:
        print("Installing requests...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "requests"])
        import requests  # noqa: F401
    return __import__("requests")


def download_joern():
    """Download joern-cli.zip from the latest release."""
    requests = ensure_requests()
    print(f"Downloading Joern from {DOWNLOAD_URL} ...")
    resp = requests.get(DOWNLOAD_URL, stream=True)
    resp.raise_for_status()
    with open(JOERN_ZIP, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Download complete.")


def unzip_joern():
    """Extract joern-cli.zip into project root."""
    print("Extracting joern-cli.zip ...")
    with zipfile.ZipFile(JOERN_ZIP, "r") as zf:
        zf.extractall(PROJECT_ROOT)
    JOERN_ZIP.unlink()
    print("Extraction complete.")


def make_executables():
    """Make joern binaries and Python frontend executable."""
    binaries = [
        JOERN_DIR / "joern",
        JOERN_DIR / "joern-parse",
        JOERN_DIR / "joern-export",
        JOERN_DIR / "pysrc2cpg",
        JOERN_DIR / "frontends" / "pysrc2cpg" / "bin" / "pysrc2cpg",
        JOERN_DIR / "bin" / "joern-parse",
        JOERN_DIR / "bin" / "joern-export",
    ]
    for p in binaries:
        if p.exists():
            p.chmod(p.stat().st_mode | 0o111)
            print(f"Made executable: {p}")
        else:
            print(f"Warning: binary not found: {p}", file=sys.stderr)


def main():
    os.chdir(PROJECT_ROOT)
    if JOERN_DIR.exists():
        print("joern-cli already exists. Skipping download.")
        make_executables()
        print("Joern is ready!")
        return

    if JOERN_ZIP.exists():
        print("joern-cli.zip already exists. Extracting...")
    else:
        download_joern()
    unzip_joern()
    make_executables()
    print("Joern is ready!")


if __name__ == "__main__":
    main()
