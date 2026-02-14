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

## 🎯 Scope: Why Python Only?

Our initial experiments focus on **Python only**, with extension to Java and C++ as secondary objectives. This scoping decision is based on:

| Reason | Explanation |
|--------|-------------|
| **Tool Maturity** | Joern's CPG extraction has the most mature and stable support for Python |
| **Research Coverage** | Python is the most heavily studied language in prior LLM attribution work |
| **Structural Distinctiveness** | Python's dynamic typing and concise syntax create distinctive structural patterns |
| **Dataset Availability** | CoDET-M4's Python subset is well-balanced across all 6 classes |

**Future Work**: Extension to Java and C++ via language-agnostic graph abstractions (CPGs provide a unified representation across languages).

> **Reference**: This scoping aligns with literature findings that "Python is both heavily studied and structurally distinctive, making it an ideal first target for graph-based LLM authorship analysis" (Undermind Literature Review, 2025).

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

We use the **CoDET-M4** benchmark dataset for our primary evaluation.

### Dataset Details

| Property | Value |
|----------|-------|
| **Source** | [HuggingFace: DaniilOr/CoDET-M4](https://huggingface.co/datasets/DaniilOr/CoDET-M4) |
| **Paper** | Orel et al. (2025). "CoDet-M4: Detecting Machine-Generated Code in Multi-Lingual, Multi-Generator and Multi-Domain Settings" [[arXiv]](https://arxiv.org/abs/2501.xxxxx) |
| **Language** | Python (primary evaluation) |
| **Task** | 6-class multi-class authorship attribution |
| **Classes** | GPT-4o, CodeLlama, Llama3.1, Nxcode, CodeQwen1.5, Human |
| **Split** | 80% train / 10% val / 10% test |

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

We compare against transformer baselines reported in the **CoDET-M4** paper (Orel et al., 2025), Table 7:

| Model | Task | Accuracy | F1 Score | Paper |
|-------|------|----------|----------|-------|
| **UniXcoder** | 6-class attribution | **79.35%** | 66.33% | [Guo et al., 2022](https://arxiv.org/abs/2203.03850) |
| **CodeT5** | 6-class attribution | **78.25%** | 62.45% | [Wang et al., 2023](https://arxiv.org/abs/2305.07922) |
| CatBoost + AST features | 6-class attribution | 66.19% | 45.42% | — |

> **Note**: These are **multi-class authorship attribution** accuracies (6 classes: 5 LLMs + Human), not binary detection. For binary human-vs-LLM detection, the same models achieve ~98% accuracy.

### Model References

| Model | HuggingFace | Paper |
|-------|-------------|-------|
| UniXcoder | [microsoft/unixcoder-base](https://huggingface.co/microsoft/unixcoder-base) | "UniXcoder: Unified Cross-Modal Pre-training for Code Representation" (ACL 2022) |
| CodeT5 | [Salesforce/codet5-base](https://huggingface.co/Salesforce/codet5-base) | "CodeT5+: Open Code Large Language Models for Code Understanding and Generation" (EMNLP 2023) |
| CodeBERT | [microsoft/codebert-base](https://huggingface.co/microsoft/codebert-base) | "CodeBERT: A Pre-Trained Model for Programming and Natural Languages" (EMNLP 2020) |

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

Following the CoDET-M4 evaluation protocol:
- **Accuracy**: Overall classification accuracy
- **Macro F1-Score**: Average F1 across all classes (handles class imbalance)
- **Precision / Recall**: Per-class and macro-averaged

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

---

## 🔬 Experimental Design

### Primary Evaluation: 6-Class Multi-Class Attribution

| Experiment | Model | Target Accuracy | Reference |
|------------|-------|-----------------|-----------|
| EXP-1 | CPG-GNN (ours) | — | This work |
| EXP-2 | UniXcoder | 79.35% | CoDET-M4, Table 7 |
| EXP-3 | CodeT5 | 78.25% | CoDET-M4, Table 7 |

> **Task**: Given a code snippet, classify which of the 6 sources generated it (GPT-4o, CodeLlama, Llama3.1, Nxcode, CodeQwen1.5, or Human).

### Ablation Studies

| Ablation | Description |
|----------|-------------|
| AST-only | Remove CFG and PDG edges |
| GNN-GAT | Replace GCNConv with GATConv |
| GNN-SAGE | Replace GCNConv with SAGEConv |
| No CodeBERT | Random node feature initialization |

### Secondary Evaluation: Robustness Under Transformations

| Transformation | Type | Tool |
|----------------|------|------|
| Comment removal | Surface | Regex / AST |
| Whitespace normalization | Surface | autopep8 |
| Variable renaming | Surface | Custom |
| Code reformatting | Structural | black |

**Metric**: Robustness ratio = (post-transformation accuracy) / (original accuracy)

### Exploratory: Hybrid Human-AI Detection

- **Task**: Ternary classification (Pure Human / Pure LLM / Hybrid)
- **Dataset**: CoDET-M4 hybrid samples (~1,000)
- **Motivation**: CoDET-M4 reports current detectors "completely fail" on hybrid scenarios
- **Note**: Both positive and negative results are valuable

---

## 📚 References

### Primary Benchmark

```bibtex
@article{orel2025codet,
  title={CoDet-M4: Detecting Machine-Generated Code in Multi-Lingual, Multi-Generator and Multi-Domain Settings},
  author={Orel, Daniil and others},
  journal={arXiv preprint},
  year={2025}
}
```

### Baseline Models

```bibtex
@inproceedings{guo2022unixcoder,
  title={UniXcoder: Unified Cross-Modal Pre-training for Code Representation},
  author={Guo, Daya and others},
  booktitle={ACL},
  year={2022}
}

@inproceedings{wang2023codet5,
  title={CodeT5+: Open Code Large Language Models for Code Understanding and Generation},
  author={Wang, Yue and others},
  booktitle={EMNLP},
  year={2023}
}

@inproceedings{feng2020codebert,
  title={CodeBERT: A Pre-Trained Model for Programming and Natural Languages},
  author={Feng, Zhangyin and others},
  booktitle={EMNLP Findings},
  year={2020}
}
```

### Code Property Graphs

```bibtex
@inproceedings{yamaguchi2014cpg,
  title={Modeling and Discovering Vulnerabilities with Code Property Graphs},
  author={Yamaguchi, Fabian and others},
  booktitle={IEEE S&P},
  year={2014}
}
```

### Contrastive Learning

```bibtex
@inproceedings{radford2021clip,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Radford, Alec and others},
  booktitle={ICML},
  year={2021}
}
```

### Tools & Resources

| Resource | Link |
|----------|------|
| CoDET-M4 Dataset | [HuggingFace](https://huggingface.co/datasets/DaniilOr/CoDET-M4) |
| Joern CPG Tool | [joern.io](https://joern.io/) / [GitHub](https://github.com/joernio/joern) |
| PyTorch Geometric | [Documentation](https://pytorch-geometric.readthedocs.io/) |
| UniXcoder | [HuggingFace](https://huggingface.co/microsoft/unixcoder-base) |
| CodeT5 | [HuggingFace](https://huggingface.co/Salesforce/codet5-base) |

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
