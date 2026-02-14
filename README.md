# Code Authorship Attribution via CPG-GNN

> **Structural Fingerprints of Large Language Models**: Code Authorship Attribution via Code Property Graph Neural Networks

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.4+-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)

## 📖 Overview

This repository contains the implementation for our CS706 Software Mining and Analysis research project investigating whether **explicit structural representations** (Code Property Graphs) processed via **Graph Neural Networks** can identify distinctive patterns in LLM-generated code for authorship attribution.

### Research Questions

1. Do different LLMs exhibit characteristic "structural fingerprints" in their generated code?
2. Can GNN-based approaches match or exceed transformer baselines (UniXcoder, CodeT5) for attribution?
3. Does contrastive learning between graph and text representations improve generalization?
4. Are CPG-based methods more robust to code transformations than sequence-based approaches?

### Key Contributions

- First systematic evaluation of CPG-based GNN approaches for LLM code authorship attribution
- First application of code-graph contrastive learning (CLIP-style) to LLM detection
- Empirical comparison of explicit graph representations vs. implicit transformer representations
- Robustness analysis under code transformations
- Exploratory analysis of hybrid human-AI code detection

---

## 📅 Project Timeline

| Week | Dates | Phase | Milestone |
|------|-------|-------|-----------|
| 1 | Feb 14–21 | Data Preparation | CPG extraction complete |
| 2 | Feb 22–28 | Model Building | GNN + Baselines ready |
| 3 | Mar 1–7 | Training Pipeline | End-to-end training works |
| 4 | Mar 8–14 | Experiments | Full experiments + contrastive learning |
| 5 | Mar 15–19 | Evaluation | Robustness + hybrid analysis |
| — | Mar 20+ | Writing | Final report |

---

## 🏗️ Repository Structure

```
LLM_Research/
├── README.md                     # This file
├── RUN_CARD.md                   # GPU run instructions (updated per experiment)
├── requirements.txt              # Python dependencies
├── main_train.py                 # Main training entry point
│
├── data/
│   ├── raw/                      # Original downloaded data
│   ├── processed/                # Cleaned JSONL files
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── test.jsonl
│   └── graphs/                   # Extracted CPG graphs
│       ├── train/
│       ├── val/
│       └── test/
│
├── src/
│   ├── data/
│   │   ├── fetch_dataset.py      # Download & split CoDET-M4
│   │   └── extract_graphs.py     # Joern CPG extraction
│   │
│   ├── features/
│   │   └── graph_processor.py    # Joern JSON → PyG HeteroData
│   │
│   ├── models/
│   │   ├── gnn_model.py          # CPG-GNN architecture
│   │   ├── unixcoder_baseline.py # UniXcoder baseline
│   │   └── codet5_baseline.py    # CodeT5 baseline
│   │
│   ├── training/
│   │   ├── trainer.py            # Training loop
│   │   └── contrastive_trainer.py # CLIP-style contrastive learning
│   │
│   └── evaluation/
│       ├── robustness.py         # Code transformation robustness
│       └── hybrid_detection.py   # Hybrid human-AI detection
│
├── checkpoints/                  # Saved model weights
├── results/                      # Experiment outputs
│   ├── experiment_log.md
│   └── ANALYSIS.md
│
├── tests/                        # Unit tests
│   └── test_graph_processor.py
│
└── docs/                         # Documentation & final report
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (for training)
- Java JDK 11+ (for Joern)

### Installation

```bash
# Clone the repository
git clone https://github.com/onsenix12/LLM_Research.git
cd LLM_Research

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric
pip install torch-geometric

# Install other dependencies
pip install transformers datasets scikit-learn tqdm

# Verify GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Install Joern (for CPG extraction)

```bash
# Download Joern
curl -L "https://github.com/joernio/joern/releases/latest/download/joern-install.sh" -o joern-install.sh

# Install
chmod +x joern-install.sh && ./joern-install.sh

# Verify installation
joern --version
```

---

## 📊 Dataset

We use the **CoDET-M4** benchmark dataset:

| Property | Value |
|----------|-------|
| Source | [HuggingFace: DaniilOr/CoDET-M4](https://huggingface.co/datasets/DaniilOr/CoDET-M4) |
| Language | Python (primary evaluation) |
| Classes | 6 (GPT-4o, CodeLlama, Llama3.1, Nxcode, CodeQwen1.5, Human) |
| Split | 80% train / 10% val / 10% test |

### Download & Prepare Data

```bash
# Step 1: Fetch and split dataset
python src/data/fetch_dataset.py

# Step 2: Extract Code Property Graphs (this takes time!)
python src/data/extract_graphs.py --limit 20  # Use --limit for testing
python src/data/extract_graphs.py              # Full extraction
```

---

## 🧠 Models

### Our Approach: CPG-GNN

Transforms source code into Code Property Graphs containing:
- **AST edges**: Syntactic structure
- **CFG edges**: Control flow
- **PDG edges**: Data dependencies

```python
from src.models.gnn_model import CodeAuthorshipGNN

model = CodeAuthorshipGNN(
    in_channels=768,      # CodeBERT embedding dim
    hidden_channels=256,
    num_classes=6
)
```

### Baselines

| Model | Reported Accuracy | Reference |
|-------|-------------------|-----------|
| UniXcoder | 79.35% | [microsoft/unixcoder-base](https://huggingface.co/microsoft/unixcoder-base) |
| CodeT5 | 78.25% | [Salesforce/codet5-base](https://huggingface.co/Salesforce/codet5-base) |

---

## 🏋️ Training

### Basic Training

```bash
# Train CPG-GNN (our method)
python main_train.py --model_type gnn --epochs 50 --batch_size 32

# Train UniXcoder baseline
python main_train.py --model_type unixcoder --epochs 50 --batch_size 16

# Train CodeT5 baseline
python main_train.py --model_type codet5 --epochs 50 --batch_size 16
```

### Command Line Arguments

| Argument | Options | Default | Description |
|----------|---------|---------|-------------|
| `--model_type` | `gnn`, `unixcoder`, `codet5` | `gnn` | Model architecture |
| `--batch_size` | int | 32 | Batch size |
| `--epochs` | int | 50 | Training epochs |
| `--lr` | float | 1e-4 | Learning rate |
| `--output_dir` | str | `results/` | Output directory |
| `--data_dir` | str | `data/graphs/` | Data directory |

### With Contrastive Learning

```bash
python main_train.py --model_type gnn --contrastive --epochs 50
```

---

## 📈 Evaluation

### Primary Metrics

- **Accuracy**: Overall classification accuracy
- **Macro F1-Score**: Average F1 across all classes (handles class imbalance)

### Run Evaluation

```bash
# Evaluate on test set
python main_train.py --model_type gnn --eval_only --checkpoint checkpoints/best_model.pt

# Robustness evaluation
python src/evaluation/robustness.py --checkpoint checkpoints/best_model.pt

# Hybrid detection (exploratory)
python src/evaluation/hybrid_detection.py --checkpoint checkpoints/best_model.pt
```

---

## 🖥️ GPU Training Protocol

> **For team members operating the GPU machine**: Follow these exact steps.

### One-Time Setup

```bash
# 1. Clone repository
git clone https://github.com/onsenix12/LLM_Research.git
cd LLM_Research

# 2. Create environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric transformers datasets scikit-learn tqdm

# 4. Verify GPU
python -c "import torch; print(torch.cuda.is_available())"
# Should print: True
```

### For Each Training Run

1. **Check team chat** for new instructions
2. **Pull latest code**: `git pull origin main`
3. **Read RUN_CARD.md** for specific commands
4. **Run the command** exactly as written
5. **Upload results** to Google Drive when complete
6. **Post in team chat**: "Training complete, results at [link]"

### If Something Goes Wrong

1. Copy the error message (screenshot or text)
2. Post in team chat immediately
3. **Do not try to fix it** — wait for help

---

## 📋 Task Assignments

| Person | Responsibilities | Key Files |
|--------|-----------------|-----------|
| **A** | Data pipeline, CPG extraction, Robustness | `src/data/`, `src/evaluation/robustness.py` |
| **B** | Graph processor, Ablations | `src/features/graph_processor.py` |
| **C** | GNN architecture, Contrastive learning | `src/models/gnn_model.py`, `src/training/contrastive_trainer.py` |
| **D** | Baselines, Trainer | `src/models/*_baseline.py`, `src/training/trainer.py` |
| **E** | Integration, GPU operations | `main_train.py`, `RUN_CARD.md` |

See [task_tracker.csv](./task_tracker.csv) for detailed task breakdown with deadlines.

---

## 📚 References

### Dataset
- CoDET-M4: [DaniilOr/CoDET-M4](https://huggingface.co/datasets/DaniilOr/CoDET-M4)

### Tools
- Joern: [https://joern.io/](https://joern.io/) | [Documentation](https://docs.joern.io/)
- PyTorch Geometric: [https://pytorch-geometric.readthedocs.io/](https://pytorch-geometric.readthedocs.io/)

### Baseline Models
- UniXcoder: [Paper](https://arxiv.org/abs/2203.03850) | [Model](https://huggingface.co/microsoft/unixcoder-base)
- CodeT5: [Paper](https://arxiv.org/abs/2305.07922) | [Model](https://huggingface.co/Salesforce/codet5-base)
- CodeBERT: [Paper](https://arxiv.org/abs/2002.08155) | [Model](https://huggingface.co/microsoft/codebert-base)

### Related Work
- CLIP (Contrastive Learning): [Paper](https://arxiv.org/abs/2103.00020)
- Graph Neural Networks for Code: [Survey](https://arxiv.org/abs/2211.01168)

---

## 🔬 Experimental Design

### Primary Evaluation: Multi-Class Attribution

| Experiment | Model | Target |
|------------|-------|--------|
| EXP-1 | CPG-GNN (ours) | — |
| EXP-2 | UniXcoder | 79.35% |
| EXP-3 | CodeT5 | 78.25% |

### Ablation Studies

| Ablation | Description |
|----------|-------------|
| AST-only | Remove CFG and PDG edges |
| GNN-GAT | Replace GCNConv with GATConv |
| GNN-SAGE | Replace GCNConv with SAGEConv |
| No CodeBERT | Random node feature initialization |

### Secondary Evaluation: Robustness

| Transformation | Type |
|----------------|------|
| Comment removal | Surface |
| Whitespace normalization | Surface |
| Variable renaming | Surface |
| Code reformatting | Structural |

**Metric**: Robustness ratio = (post-transformation accuracy) / (original accuracy)

### Exploratory: Hybrid Detection

- **Task**: Ternary classification (Pure Human / Pure LLM / Hybrid)
- **Dataset**: CoDET-M4 hybrid samples (~1,000)
- **Note**: Both positive and negative results are valuable

---

## 📄 License

This project is for academic research purposes (CS706 - SMU).

---

## 👥 Team

**Team CodeDNA** — CS706 Software Mining and Analysis, Singapore Management University

---

## 📞 Contact

For questions about this project, please open an issue or contact the team via course channels.

---

*Last updated: February 15, 2025*
