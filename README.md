# LLM Code Authorship Attribution

A **Graph Neural Network (GNN)** project to detect which LLM (GPT-4, Llama-3, CodeLlama, etc.) wrote a piece of code. Data comes from [CoDET-M4](https://huggingface.co/datasets/DaniilOr/CoDET-M4); we use **Joern** to extract code graphs and train a GNN (or CodeBERT baseline) for classification.

---

## Table of Contents

- [Get the code & push your updates](#get-the-code--push-your-updates)
- [What each person needs to do](#what-each-person-needs-to-do)
- [Project structure & files](#project-structure--files)
- [Team roles & deliverables](#team-roles--deliverables)
- [Workflow: Laptop vs Lab](#workflow-laptop-vs-lab)
- [Quick start (local / Dev Container)](#quick-start-local--dev-container)
- [Lab server setup (Person E)](#lab-server-setup-person-e)
- [Troubleshooting](#troubleshooting)

---

## Get the code & push your updates

**Everyone:** Use this workflow to download the repo and push your changes to GitHub.

### 1. Download (clone) the repo

First time only — get a copy on your machine:

```bash
git clone https://github.com/onsenix12/LLM_Research.git
cd LLM_Research
```

*(If you use SSH: `git clone git@github.com:onsenix12/LLM_Research.git`)*

### 2. Before you start working — pull latest

Every time you sit down to work, get the latest changes from GitHub:

```bash
cd LLM_Research
git pull origin main
```

### 3. Do your work

Edit only the files you own (see [What each person needs to do](#what-each-person-needs-to-do)). Test with small data (e.g. limit 20 samples) so you don’t need the full dataset.

### 4. Push your updates to GitHub

When you’re ready to share your changes:

```bash
# See what you changed
git status

# Stage the files you changed (use specific paths or . for all)
git add src/data_prep/fetch_dataset.py
# or: git add .

# Commit with a short message
git commit -m "Add balance/split logic to fetch_dataset"

# Push to GitHub (first time: git push -u origin main)
git push origin main
```

**Summary:** `git pull` → work → `git add` → `git commit -m "message"` → `git push origin main`

---

## What each person needs to do

### Person A – Data Engineer

| Step | What to do |
|------|------------|
| **Own** | Everything in `src/data_prep/`: `fetch_dataset.py`, `extract_graphs.py`, `setup_joern.py`. |
| **Deliver** | (1) CoDET-M4 fetched and split into train/val/test (e.g. `data/processed/*.jsonl`). (2) Joern graphs in `data/graphs/train/`, `data/graphs/val/`, `data/graphs/test/`. |
| **Test** | Run with a small limit (e.g. 20 samples). If the pipeline works for 20, it will work for 6,000. |
| **Person E** | If `data/` is too big for Git, send the full `data/graphs/` (or a zip) to Person E for the lab server. |

### Person B – Feature Engineer

| Step | What to do |
|------|------------|
| **Own** | Everything in `src/features/`: especially `graph_processor.py`. |
| **Deliver** | Code that turns Joern JSONs in `data/graphs/` into PyTorch Geometric `HeteroData` (and/or tokenized inputs for CodeBERT) so `main_train.py` can build dataloaders. |
| **Test** | Load 20 graphs and produce a small batch; no need to run full training. |

### Person C – GNN Architect

| Step | What to do |
|------|------------|
| **Own** | `src/models/gnn_model.py`. |
| **Deliver** | GNN model that takes graph input (from Person B’s pipeline) and outputs class logits for the authorship classes. |
| **Test** | Forward pass on a small batch of graphs; integrate with `main_train.py` when ready. |

### Person D – Baselines & Ops

| Step | What to do |
|------|------------|
| **Own** | `src/models/baseline_model.py`, `src/training/` (e.g. `trainer.py`). |
| **Deliver** | (1) CodeBERT (or other) baseline in `baseline_model.py`. (2) Trainer: train/eval loop, checkpoint saving, logging. |
| **Test** | One epoch on a tiny batch; confirm checkpoints are written. |

### Person E – Lab Commander

| Step | What to do |
|------|------------|
| **Own** | `main_train.py`, `src/evaluation/` (e.g. `robustness.py`). |
| **Deliver** | (1) Wire A/B/C/D’s code in `main_train.py` and run full training on the lab GPU. (2) Run evaluation/attacks; report accuracy, F1, and share checkpoints. |
| **Workflow** | Pull latest from GitHub → get `data/graphs/` from Person A (if not in repo) → run `python main_train.py --device cuda --epochs 50 --batch_size 32` (see [Lab server setup](#lab-server-setup-person-e)). |

---

## Project structure & files

| Path | Purpose | Owner |
|------|--------|--------|
| **`main_train.py`** | Entry point: train GNN or CodeBERT. Run with `--epochs`, `--batch_size`, `--device cuda`. | Person E |
| **`check_labels.py`** | Utility to scan CoDET-M4 and list unique model names (labels). | Anyone |
| **`requirements.txt`** | Python deps: `torch`, `numpy`, `tqdm`. Add `datasets`, `transformers`, etc. as needed. | — |
| **`.devcontainer/`** | Dockerfile and devcontainer config for consistent dev environment. | — |
| **`data/raw/`** | Raw CoDET-M4 downloads / CSVs (gitignored or .gitkeep). | Person A |
| **`data/processed/`** | Processed splits: `train.jsonl`, `val.jsonl`, `test.jsonl` (metadata + paths). | Person A |
| **`data/graphs/{train,val,test}/`** | Joern output: one JSON per sample (e.g. `0.json`, `1.json`). | Person A → Person E |
| **`src/data_prep/`** | **Data Engineer:** Fetch CoDET-M4, balance/split, run Joern, extract graphs. | Person A |
| **`src/features/`** | **Feature Engineer:** Turn Joern JSONs into PyTorch Geometric `HeteroData` (and/or CodeBERT inputs). | Person B |
| **`src/models/`** | **Models:** GNN (`gnn_model.py`) and baseline CodeBERT (`baseline_model.py`). | Person C, D |
| **`src/training/`** | **Training loop:** Trainer, checkpoints, logging. | Person D |
| **`src/evaluation/`** | **Evaluation:** Robustness attacks, metrics. | Person E |

### Key source files

- **`src/data_prep/fetch_dataset.py`** — Stream CoDET-M4, filter by language/label, balance and split into train/val/test.
- **`src/data_prep/extract_graphs.py`** — Run Joern on source files and write graph JSONs to `data/graphs/`.
- **`src/data_prep/setup_joern.py`** — Joern CLI setup (install separately; see comments in repo).
- **`src/features/graph_processor.py`** — Load Joern JSON → PyTorch Geometric `HeteroData`.
- **`src/models/gnn_model.py`** — GNN for code authorship.
- **`src/models/baseline_model.py`** — CodeBERT-based classifier.
- **`src/training/trainer.py`** — Training step, epoch loop, checkpointing.
- **`src/evaluation/robustness.py`** — Attack scripts to test model robustness.

---

## Team roles & deliverables

| Role | Focus | Your deliverables |
|------|--------|-------------------|
| **Person A – Data Engineer** | `src/data_prep/` | CoDET-M4 fetched and split; Joern graphs in `data/graphs/{train,val,test}/`. Send full `data/` to Person E if too large for Git. |
| **Person B – Feature Engineer** | `src/features/` | `GraphProcessor` so `main_train.py` can build datasets from `data/graphs/`. |
| **Person C – GNN Architect** | `src/models/gnn_model.py` | GNN that takes graph input and outputs class logits. |
| **Person D – Baselines & Ops** | `src/models/baseline_model.py`, `src/training/` | CodeBERT baseline; Trainer (train/eval loop, checkpoints, logging). |
| **Person E – Lab Commander** | `main_train.py`, `src/evaluation/` | Integrate modules; run full training on GPU; run evaluation; share results and checkpoints. |

---

## Workflow: Laptop vs Lab

### Laptop team (Persons A, B, C, D)

- **Goal:** Build and debug your modules locally. You do **not** need to run full-scale training.
- **Test small:** Use a **limit** (e.g. `LIMIT=20` or `--limit 20`) in scripts so they run on ~20 samples. If it works for 20, it will scale to the full set.

### Lab Commander (Person E)

1. Pull latest code from GitHub.
2. Get full `data/` (or at least `data/graphs/train/`) from Person A if not in the repo.
3. Run full training, e.g.:  
   `python main_train.py --device cuda --epochs 50 --batch_size 32`
4. Share results (accuracy, F1, etc.) and trained checkpoints with the team.

---

## Quick start (local / Dev Container)

1. **Open in Dev Container**  
   Use **Dev Containers: Reopen in Container** so the environment matches the team.

2. **Small data (optional)**  
   ```bash
   python src/data_prep/fetch_dataset.py
   ```  
   (Downloads CoDET-M4; you can stop early if you only need a small subset.)

3. **Extract graphs (dry run with limit)**  
   ```bash
   python src/data_prep/extract_graphs.py   # use LIMIT=20 or equivalent if available
   ```

4. **Dummy training run**  
   ```bash
   python main_train.py --epochs 1 --batch_size 4
   ```  
   (Add `--debug` if your code supports it.)

---

## Lab server setup (Person E)

### 1. Clone and build Docker

```bash
git clone https://github.com/onsenix12/LLM_Research.git LLM_Research
cd LLM_Research
docker build -t llm-research:lab -f .devcontainer/Dockerfile .
```

If the team adds a GPU Dockerfile at the repo root, use that instead:

```bash
docker build -t llm-research:lab -f Dockerfile .
```

### 2. Run container with GPU

```bash
docker run --gpus all -it --rm -v $(pwd):/workspace llm-research:lab bash
```

(On some systems you may need `nvidia-docker` or `--runtime=nvidia`. Use a CUDA base image for GPU.)

### 3. Check CUDA

Inside the container:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Expect `True`. Device name:

```bash
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

### 4. Data layout

Training expects Joern graph JSONs under `data/`:

```
LLM_Research/
└── data/
    └── graphs/
        ├── train/   # e.g. 0.json, 1.json, … (~6k files from Person A)
        ├── val/
        └── test/
```

- Copy `data/` (or at least `data/graphs/train/`) from Person A into the repo root on the lab machine, or mount it so the container sees the same paths.
- Default: `--data_dir data/graphs/train`. Override if your layout differs: `--data_dir /path/to/graphs/train`.

### 5. Run full training

From project root (inside container or host with same env):

```bash
python main_train.py --epochs 50 --batch_size 32 --device cuda
```

With explicit paths:

```bash
python main_train.py --epochs 50 --batch_size 32 --device cuda \
  --data_dir data/graphs/train \
  --checkpoint_dir checkpoints
```

Checkpoints go to `checkpoints/` (or `--checkpoint_dir`).

---

## Troubleshooting

### CUDA out of memory (OOM)

1. Reduce batch size:  
   `python main_train.py --epochs 50 --batch_size 16 --device cuda`  
   Then try `8` or `4` if needed.
2. Reduce model size or sequence length in code if available (e.g. smaller `hidden_channels`, `max_seq_length`).
3. Make sure no other heavy GPU jobs are using the same device.

### Joern / graph extraction

- Joern CLI is installed separately (see `src/data_prep/setup_joern.py` or project docs). Ensure the path is set so `extract_graphs.py` can call it.

---

For more detail, see [Project structure & files](#project-structure--files) and [What each person needs to do](#what-each-person-needs-to-do).
