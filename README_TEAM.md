# 👥 LLM Code Authorship Attribution - Team Guide

## 🚀 The Mission
We are building a Graph Neural Network (GNN) to detect which LLM (GPT-4, Llama-3, etc.) wrote a piece of code.

## 🗺️ Roles & Responsibilities

| Role | Member | Focus Area | Key Files to Own |
| :--- | :--- | :--- | :--- |
| **Person A** | (Name) | **Data Engineer** | `src/data_prep/` (Joern Scripts, Data Cleaning) |
| **Person B** | (Name) | **Feature Engineer** | `src/features/` (Graph-to-PyTorch conversion, CodeBERT Embedding) |
| **Person C** | (Name) | **GNN Architect** | `src/models/gnn_model.py` (Designing the GNN Layers) |
| **Person D** | (Name) | **Baselines & Ops** | `src/models/baseline_model.py`, `src/training/` (Trainer loop, Logging) |
| **Person E** | (Name) | **Lab Commander** | `main_train.py`, `src/evaluation/` (Running Experiments on GPU, Robustness Attacks) |

---

## 🛠️ The Workflow

### 1. The "Laptop Team" (Persons A, B, C, D)
* **Goal:** Build and debug your specific modules locally.
* **Constraint:** You do **NOT** need to run the full training on your laptop.
* **Test Mode:** Use the `LIMIT=20` flag in your scripts to test with just 20 files. If it works for 20, it will work for 6,000.

### 2. The "Lab Commander" (Person E)
* **Goal:** Integrate the modules and run the full-scale experiments.
* **Responsibility:**
    1.  Pull the latest code from GitHub.
    2.  Receive the full processed dataset from Person A (if it's too big for Git).
    3.  Run `python main_train.py --device cuda --epochs 50`.
    4.  Share the results (Accuracy, F1-Score) and trained models with the team.

---

## 📂 Directory Map
* **`src/data_prep/`**: Scripts to download CoDET-M4 and run Joern. (Person A)
* **`src/features/`**: Logic to turn Joern JSONs into `HeteroData` objects. (Person B)
* **`src/models/`**: The brain. GNN and CodeBERT architectures. (Person C & D)
* **`src/training/`**: The muscle. Training loops, saving checkpoints. (Person D)
* **`src/evaluation/`**: The test. Attack scripts to break the model. (Person E)

## ⚡ Quick Start (Local Dev)
1.  **Build Container:** `Dev Containers: Reopen in Container`
2.  **Generate Small Data:** `python src/data_prep/fetch_dataset.py` (It will get 6,000, but you can stop it early if needed).
3.  **Extract Graphs (Dry Run):** `python src/data_prep/extract_graphs.py` (Limit 20).
4.  **Run Dummy Training:** `python main_train.py --epochs 1 --batch_size 4 --debug`
