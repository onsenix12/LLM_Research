# Code Authorship Attribution: Project Action Plan

> **Project Goal**: Build a CPG-based GNN framework for LLM code authorship attribution, evaluated against transformer baselines on the CoDET-M4 benchmark.

## 📅 Timeline Overview

| Week | Dates | Phase | Milestone |
|------|-------|-------|-----------|
| 1 | Feb 14–21 | Data Preparation | CPG extraction complete, sample files ready |
| 2 | Feb 22–28 | Model Building | GNN + Baselines architectures complete |
| 3 | Mar 1–7 | Training Pipeline | End-to-end training runs successfully |
| 4 | Mar 8–14 | Primary Experiments | Full experiments + contrastive learning |
| 5 | Mar 15–19 | Secondary Evaluation | Robustness + hybrid analysis complete |
| — | Mar 20+ | Writing | Final report and findings |

---

## 🏭 The Assembly Line

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Phase 1    │───▶│  Phase 2    │───▶│  Phase 3    │───▶│  Phase 4    │───▶│  Phase 5    │
│ Raw Data    │    │ Translation │    │  Training   │    │ Experiments │    │ Evaluation  │
│ + CPG       │    │ + Models    │    │  Pipeline   │    │ + Contrast  │    │ + Analysis  │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
   Person A          Person B,C,D       Person D,E         Everyone           Everyone
```

---

## 📋 Phase 1: Data Preparation (Week 1: Feb 14–21)

**Owner**: Person A  
**Goal**: Produce clean data files and CPG graphs that everyone else can use.

### Task 1.1: Fetch & Split Dataset

| Item | Details |
|------|---------|
| **Script** | `src/data/fetch_dataset.py` |
| **Deadline** | Feb 16 (Sun) |
| **Depends On** | None — start immediately |

**Steps**:
1. Install the `datasets` library: `pip install datasets`
2. Download CoDET-M4: `DaniilOr/CoDET-M4` from HuggingFace
3. Filter to **Python only** (as specified in paper's primary evaluation)
4. Keep only the 6 classes: `GPT-4o`, `CodeLlama`, `Llama3.1`, `Nxcode`, `CodeQwen1.5`, `Human`
5. Verify data is balanced across classes (check counts)
6. Split: **80% train / 10% validation / 10% test**
7. Save to `data/processed/`:
   - `train.jsonl`
   - `val.jsonl`
   - `test.jsonl`

**Output Format** (each line in JSONL):
```json
{"code": "def example():\n    return 42", "label": "GPT-4o", "id": 0}
```

**Definition of Done**:
- [ ] All three `.jsonl` files exist in `data/processed/`
- [ ] Each file contains balanced samples across 6 classes
- [ ] Total sample count documented in PR/commit message
- [ ] Quick validation: `wc -l data/processed/*.jsonl` shows expected counts

---

### Task 1.2: Extract Code Property Graphs

| Item | Details |
|------|---------|
| **Script** | `src/data/extract_graphs.py` |
| **Deadline** | Feb 21 (Fri) |
| **Depends On** | Task 1.1 |

**Prerequisites**:
- Install Java (Joern requires JDK 11+)
- Install Joern CLI: https://docs.joern.io/installation

**Steps**:
1. Iterate over each `.jsonl` file from Task 1.1
2. For each code snippet:
   - Write code to a temp `.py` file
   - Run `joern-parse` to generate `cpg.bin`
   - Run `joern-export --repr cpg14 --format json` to extract graph
3. Save output to `data/graphs/{split}/{id}.json`

**⚠️ IMPORTANT FOR TESTING**:
```python
LIMIT = 20  # Only process 20 files while testing!
```

**Output Structure**:
```
data/
└── graphs/
    ├── train/
    │   ├── 0.json
    │   ├── 1.json
    │   └── ...
    ├── val/
    └── test/
```

**Sample Output Format** (simplified):
```json
{
  "nodes": [
    {"id": 1, "label": "METHOD", "code": "def example()"},
    {"id": 2, "label": "RETURN", "code": "return 42"}
  ],
  "edges": [
    {"src": 1, "dst": 2, "type": "AST"},
    {"src": 1, "dst": 2, "type": "CFG"}
  ]
}
```

**Definition of Done**:
- [ ] Joern installed and working locally
- [ ] Script processes all splits (train/val/test)
- [ ] JSON files contain nodes and edges with types (AST, CFG, DDG/PDG)
- [ ] **CRITICAL**: Send 5 sample `.json` files to Person B by Feb 17 (Mon) so they can start early

---

### 🚨 Unblock Checkpoint (Feb 17)

**Person A must deliver by Monday Feb 17**:
- [ ] 5 sample CPG JSON files uploaded to shared Google Drive folder
- [ ] Post in team chat: "Sample graphs ready at [link]"

This unblocks Person B to start Task 2.1 in parallel.

---

## 📋 Phase 2: Translation & Model Building (Week 2: Feb 22–28)

### Task 2.1: Graph Processor (The Bridge)

| Item | Details |
|------|---------|
| **Owner** | Person B |
| **Script** | `src/features/graph_processor.py` |
| **Deadline** | Feb 25 (Tue) |
| **Depends On** | Task 1.2 (needs sample `.json` files to test) |

**Goal**: Convert Joern JSON → PyTorch Geometric `HeteroData` objects.

**Steps**:
1. Parse nodes from Joern JSON
2. For each node, extract the `code` text
3. Tokenize using CodeBERT tokenizer:
   ```python
   from transformers import AutoTokenizer
   tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
   input_ids = tokenizer(node_text, return_tensors="pt", truncation=True, max_length=512)
   ```
4. Parse edges and separate by type:
   - `AST` edges → syntactic structure
   - `CFG` edges → control flow
   - `DDG`/`PDG` edges → data dependencies
5. Convert edges to PyTorch `edge_index` tensors (shape `[2, num_edges]`)
6. Assemble into `HeteroData` object:
   ```python
   from torch_geometric.data import HeteroData
   data = HeteroData()
   data['node'].x = node_features  # [num_nodes, feature_dim]
   data['node', 'AST', 'node'].edge_index = ast_edges
   data['node', 'CFG', 'node'].edge_index = cfg_edges
   data['node', 'PDG', 'node'].edge_index = pdg_edges
   data.y = label  # class index 0-5
   ```

**Main Function**:
```python
def process_json_to_pyg(json_path: str, label: int) -> HeteroData:
    """Convert a single Joern JSON file to PyTorch Geometric HeteroData."""
    pass  # Implement this
```

**Definition of Done**:
- [ ] Function returns valid `HeteroData` object
- [ ] Can batch multiple graphs using `DataLoader`
- [ ] Unit test passes on 5 sample files
- [ ] Document edge type mapping (which Joern edge types → which PyG edge types)

---

### Task 2.2: GNN Architecture

| Item | Details |
|------|---------|
| **Owner** | Person C |
| **Script** | `src/models/gnn_model.py` |
| **Deadline** | Feb 26 (Wed) |
| **Depends On** | None to write; Task 2.1 to test |

**Goal**: Build a heterogeneous GNN that processes CPG graphs.

**Architecture**:
```
Input: HeteroData
    ↓
[Node Embedding Layer] - Project node features to shared space
    ↓
[HeteroConv Layer(s)] - Message passing on AST/CFG/PDG edges
    ↓
[Global Mean Pool] - Aggregate to single graph embedding
    ↓
[Linear Classifier] - Output 6 classes
```

**Implementation**:
```python
import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, GCNConv, SAGEConv, global_mean_pool

class CodeAuthorshipGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes=6):
        super().__init__()
        # Define HeteroConv with different edge types
        self.conv1 = HeteroConv({
            ('node', 'AST', 'node'): GCNConv(in_channels, hidden_channels),
            ('node', 'CFG', 'node'): GCNConv(in_channels, hidden_channels),
            ('node', 'PDG', 'node'): GCNConv(in_channels, hidden_channels),
        })
        # Add more layers as needed
        self.classifier = nn.Linear(hidden_channels, num_classes)
    
    def forward(self, x_dict, edge_index_dict, batch):
        # Message passing
        x = self.conv1(x_dict, edge_index_dict)
        # Pooling
        x = global_mean_pool(x['node'], batch)
        # Classification
        return self.classifier(x)
```

**Definition of Done**:
- [ ] Model compiles without errors
- [ ] Forward pass works with dummy `HeteroData` input
- [ ] Output shape is `[batch_size, 6]`
- [ ] Document hyperparameters (hidden_channels, num_layers, etc.)

---

### Task 2.3: UniXcoder Baseline

| Item | Details |
|------|---------|
| **Owner** | Person D |
| **Script** | `src/models/unixcoder_baseline.py` |
| **Deadline** | Feb 27 (Thu) |
| **Depends On** | None |

**Goal**: Implement UniXcoder baseline (reported 79.35% in CoDET-M4 paper).

**Implementation**:
```python
from transformers import AutoModel, AutoTokenizer
import torch.nn as nn

class UniXcoderClassifier(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("microsoft/unixcoder-base")
        self.classifier = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_embedding)
```

**Definition of Done**:
- [ ] Model loads pretrained weights successfully
- [ ] Forward pass works with tokenized code input
- [ ] Output shape is `[batch_size, 6]`

---

### Task 2.4: CodeT5 Baseline

| Item | Details |
|------|---------|
| **Owner** | Person D |
| **Script** | `src/models/codet5_baseline.py` |
| **Deadline** | Feb 28 (Fri) |
| **Depends On** | None |

**Goal**: Implement CodeT5 baseline (reported 78.25% in CoDET-M4 paper).

**Implementation**:
```python
from transformers import AutoModel, AutoTokenizer
import torch.nn as nn

class CodeT5Classifier(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("Salesforce/codet5-base")
        self.classifier = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use encoder output, pooled
        pooled = outputs.last_hidden_state.mean(dim=1)
        return self.classifier(pooled)
```

**Definition of Done**:
- [ ] Model loads pretrained weights successfully
- [ ] Forward pass works with tokenized code input
- [ ] Output shape is `[batch_size, 6]`

---

## 📋 Phase 3: Training Pipeline (Week 3: Mar 1–7)

### Task 3.1: Training Loop

| Item | Details |
|------|---------|
| **Owner** | Person D |
| **Script** | `src/training/trainer.py` |
| **Deadline** | Mar 4 (Tue) |
| **Depends On** | None to write; Tasks 2.1–2.4 to test |

**Goal**: Reusable `Trainer` class for all models.

**Implementation**:
```python
import torch
from sklearn.metrics import accuracy_score, f1_score

class Trainer:
    def __init__(self, model, optimizer, device='cuda'):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = torch.nn.CrossEntropyLoss()
        self.device = device
    
    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        for batch in dataloader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(batch)
            loss = self.criterion(out, batch.y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)
    
    def evaluate(self, dataloader):
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                out = self.model(batch)
                preds = out.argmax(dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(batch.y.cpu().tolist())
        
        return {
            'accuracy': accuracy_score(all_labels, all_preds),
            'macro_f1': f1_score(all_labels, all_preds, average='macro')
        }
    
    def save_checkpoint(self, path):
        torch.save(self.model.state_dict(), path)
```

**Definition of Done**:
- [ ] Trainer handles both GNN and baseline models
- [ ] Logs loss and metrics per epoch
- [ ] Saves checkpoints to `checkpoints/` folder
- [ ] Computes Accuracy and Macro F1-Score (per paper requirements)

---

### Task 3.2: Main Training Script (The Factory Manager)

| Item | Details |
|------|---------|
| **Owner** | Person E |
| **Script** | `main_train.py` |
| **Deadline** | Mar 7 (Fri) |
| **Depends On** | All previous tasks |

**Goal**: Single entry point that orchestrates everything.

**Command Line Interface**:
```bash
python main_train.py \
    --model_type gnn \
    --batch_size 32 \
    --epochs 50 \
    --lr 1e-4 \
    --output_dir results/gnn_experiment_1
```

**Arguments**:
| Argument | Options | Default |
|----------|---------|---------|
| `--model_type` | `gnn`, `unixcoder`, `codet5` | `gnn` |
| `--batch_size` | int | 32 |
| `--epochs` | int | 50 |
| `--lr` | float | 1e-4 |
| `--output_dir` | str | `results/` |
| `--data_dir` | str | `data/graphs/` |

**Implementation Outline**:
```python
import argparse
from torch_geometric.loader import DataLoader

def main(args):
    # 1. Load data
    train_data = load_dataset(args.data_dir, split='train')
    val_data = load_dataset(args.data_dir, split='val')
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    
    # 2. Initialize model
    if args.model_type == 'gnn':
        model = CodeAuthorshipGNN(...)
    elif args.model_type == 'unixcoder':
        model = UniXcoderClassifier()
    elif args.model_type == 'codet5':
        model = CodeT5Classifier()
    
    # 3. Initialize optimizer and trainer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    trainer = Trainer(model, optimizer)
    
    # 4. Training loop
    for epoch in range(args.epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        print(f"Epoch {epoch}: Loss={train_loss:.4f}, Acc={val_metrics['accuracy']:.4f}, F1={val_metrics['macro_f1']:.4f}")
        
        trainer.save_checkpoint(f"{args.output_dir}/model_epoch_{epoch}.pt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Add arguments...
    args = parser.parse_args()
    main(args)
```

**Definition of Done**:
- [ ] Script runs end-to-end without errors
- [ ] Supports all three model types
- [ ] Produces checkpoint files and logs
- [ ] Successfully completes one full training run on GPU

---

## 🖥️ GPU Training Protocol

> **Important**: The GPU machine is operated by a team member who needs detailed step-by-step instructions. All development and debugging should happen on local machines first.

### For Developers (Persons A, B, C, D)

Before handing off to GPU:
1. **Test everything locally** on a small subset (20 samples)
2. **Verify the script runs** from start to finish without errors
3. **Package the code**:
   ```bash
   git add -A
   git commit -m "Ready for GPU training - [experiment name]"
   git push origin main
   ```
4. **Upload large data files** to Google Drive (if not in repo)
5. **Create a "Run Card"** (see template below)

### Run Card Template

Create a file `RUN_CARD.md` in the repo root for each experiment:

```markdown
# Run Card: [Experiment Name]

## Date: [YYYY-MM-DD]
## Prepared by: [Your Name]

### Step 1: Setup (One-time only)
[Copy-paste these commands exactly]

### Step 2: Download Data
[Exact commands or Google Drive links]

### Step 3: Run Training
[Single command to run]

### Step 4: Upload Results
[Where to put the output files]

### Expected Runtime: [X hours]
### Expected Output: [What files should be produced]
```

---

### For GPU Operator (Person E)

#### One-Time Setup (Do this once)

Open Terminal and copy-paste these commands one at a time:

```bash
# 1. Clone the repository
git clone https://github.com/[YOUR-REPO]/code-authorship-attribution.git
cd code-authorship-attribution

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
pip install transformers datasets scikit-learn tqdm

# 4. Verify GPU is working
python -c "import torch; print(torch.cuda.is_available())"
# Should print: True
```

#### For Each Training Run

1. **Check team chat** for new Run Card instructions
2. **Pull latest code**:
   ```bash
   cd code-authorship-attribution
   git pull origin main
   ```
3. **Read the RUN_CARD.md** in the repo
4. **Follow the steps exactly** as written
5. **When complete**, upload results:
   - Copy output folder to Google Drive
   - Post in team chat: "Training complete, results at [link]"

#### If Something Goes Wrong

1. **Copy the error message** (screenshot or select all text)
2. **Post in team chat** immediately
3. **Do not try to fix it** — wait for developer to debug

---

## 📋 Phase 4: Primary Experiments + Contrastive Learning (Week 4: Mar 8–14)

### Task 4.1: Run Full Experiments

| Item | Details |
|------|---------|
| **Owner** | All (Person E operates GPU) |
| **Deadline** | Mar 11 (Tue) |
| **Depends On** | All Phase 3 tasks |

**Experiments to Run**:

| Experiment | Model | Command |
|------------|-------|---------|
| EXP-1 | GNN (ours) | `python main_train.py --model_type gnn --epochs 50` |
| EXP-2 | UniXcoder | `python main_train.py --model_type unixcoder --epochs 50` |
| EXP-3 | CodeT5 | `python main_train.py --model_type codet5 --epochs 50` |

**Definition of Done**:
- [ ] All three models trained to completion
- [ ] Metrics recorded: Accuracy, Macro F1 for each
- [ ] Checkpoints saved for best models
- [ ] Results documented in `results/experiment_log.md`

---

### Task 4.2: Ablation Studies

| Item | Details |
|------|---------|
| **Owner** | Person B, C |
| **Deadline** | Mar 12 (Wed) |
| **Depends On** | Task 4.1 |

**Ablations**:

| Ablation | What to Change |
|----------|----------------|
| AST-only | Remove CFG and PDG edges, keep only AST |
| GNN Variant: GAT | Replace GCNConv with GATConv |
| GNN Variant: SAGE | Replace GCNConv with SAGEConv |
| No node features | Use random/one-hot instead of CodeBERT embeddings |

---

### Task 4.3: Contrastive Learning Integration

| Item | Details |
|------|---------|
| **Owner** | Person C, D |
| **Script** | `src/training/contrastive_trainer.py` |
| **Deadline** | Mar 14 (Fri) |
| **Depends On** | Task 4.1 |

**Goal**: Add CLIP-style contrastive loss to align graph and text embeddings.

**Loss Function** (from paper):
```python
def contrastive_loss(graph_embeds, text_embeds, temperature=0.07):
    """
    CLIP-style contrastive loss.
    graph_embeds: [batch, dim] - from GNN
    text_embeds: [batch, dim] - from CodeBERT/UniXcoder
    """
    # Normalize embeddings
    graph_embeds = F.normalize(graph_embeds, dim=1)
    text_embeds = F.normalize(text_embeds, dim=1)
    
    # Compute similarity matrix
    logits = torch.matmul(graph_embeds, text_embeds.T) / temperature
    
    # Labels: diagonal elements are positives
    labels = torch.arange(len(logits), device=logits.device)
    
    # Symmetric loss
    loss_g2t = F.cross_entropy(logits, labels)
    loss_t2g = F.cross_entropy(logits.T, labels)
    
    return (loss_g2t + loss_t2g) / 2
```

**Definition of Done**:
- [ ] Contrastive loss implemented and tested
- [ ] Joint training pipeline: contrastive pretrain → classifier fine-tune
- [ ] Compare: with vs. without contrastive pretraining

---

## 📋 Phase 5: Secondary Evaluation & Analysis (Week 5: Mar 15–19)

### Task 5.1: Robustness Analysis

| Item | Details |
|------|---------|
| **Owner** | Person A, B |
| **Script** | `src/evaluation/robustness.py` |
| **Deadline** | Mar 17 (Mon) |
| **Depends On** | Task 4.1 |

**Transformations to Implement**:

| Type | Transformation | Implementation |
|------|----------------|----------------|
| Surface | Comment removal | Regex or AST-based stripping |
| Surface | Whitespace normalization | `autopep8` or manual |
| Surface | Variable renaming | Random identifier replacement |
| Structural | Code reformatting | `black` formatter |

**Evaluation Protocol**:
1. Take stratified subset from test set (e.g., 500 samples)
2. Apply each transformation
3. Re-evaluate all models on transformed code
4. Compute robustness ratio: `post_transform_acc / original_acc`

**Definition of Done**:
- [ ] Transformation pipeline working
- [ ] Results table comparing GNN vs baselines on each transformation
- [ ] Analysis of which model degrades most/least

---

### Task 5.2: Hybrid Human-AI Detection (Exploratory)

| Item | Details |
|------|---------|
| **Owner** | Person C, D |
| **Script** | `src/evaluation/hybrid_detection.py` |
| **Deadline** | Mar 18 (Tue) |
| **Depends On** | Task 4.1 |

**Goal**: Explore if CPG-GNN can detect hybrid human-AI code.

**Setup**:
1. Use CoDET-M4 hybrid samples (~1,000 samples)
2. Frame as ternary classification: Pure Human / Pure LLM / Hybrid
3. Modify classifier head for 3 classes
4. Compare CPG-GNN vs transformer baselines

**Note**: This is exploratory. Both positive and negative results are valuable.

**Definition of Done**:
- [ ] Hybrid subset extracted from CoDET-M4
- [ ] Ternary classifier trained and evaluated
- [ ] Error analysis: what types of hybrid code are hardest?

---

### Task 5.3: Results Compilation & Analysis

| Item | Details |
|------|---------|
| **Owner** | All |
| **Deadline** | Mar 19 (Wed) |
| **Depends On** | All previous tasks |

**Deliverables**:

1. **Results Tables**:
   - Table 1: Primary multi-class attribution results (Accuracy, Macro F1)
   - Table 2: Ablation study results
   - Table 3: Robustness analysis
   - Table 4: Hybrid detection results

2. **Figures**:
   - Confusion matrices for each model
   - Training curves (loss, accuracy over epochs)
   - Bar charts comparing models

3. **Analysis Document** (`results/ANALYSIS.md`):
   - Which hypothesis supported/rejected?
   - Key insights and surprises
   - Limitations observed
   - Future work directions

---

## 📁 Repository Structure

```
code-authorship-attribution/
├── README.md                    # This file
├── RUN_CARD.md                  # Current GPU run instructions
├── requirements.txt             # Python dependencies
├── main_train.py                # Main training entry point
│
├── data/
│   ├── raw/                     # Original downloaded data
│   ├── processed/               # Cleaned JSONL files
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── test.jsonl
│   └── graphs/                  # Extracted CPG graphs
│       ├── train/
│       ├── val/
│       └── test/
│
├── src/
│   ├── data/
│   │   ├── fetch_dataset.py     # Task 1.1
│   │   └── extract_graphs.py    # Task 1.2
│   │
│   ├── features/
│   │   └── graph_processor.py   # Task 2.1
│   │
│   ├── models/
│   │   ├── gnn_model.py         # Task 2.2
│   │   ├── unixcoder_baseline.py # Task 2.3
│   │   └── codet5_baseline.py   # Task 2.4
│   │
│   ├── training/
│   │   ├── trainer.py           # Task 3.1
│   │   └── contrastive_trainer.py # Task 4.3
│   │
│   └── evaluation/
│       ├── robustness.py        # Task 5.1
│       └── hybrid_detection.py  # Task 5.2
│
├── checkpoints/                 # Saved model weights
├── results/                     # Experiment outputs
│   ├── experiment_log.md
│   └── ANALYSIS.md
│
└── tests/                       # Unit tests
    └── test_graph_processor.py
```

---

## ✅ Quick Reference: Who Does What

| Person | Primary Responsibilities | Key Deadlines |
|--------|-------------------------|---------------|
| **A** | Data pipeline, CPG extraction, Robustness transforms | Feb 16, Feb 21, Mar 17 |
| **B** | Graph processor (Joern → PyG), Ablations | Feb 25, Mar 12 |
| **C** | GNN architecture, Contrastive learning, Hybrid detection | Feb 26, Mar 14, Mar 18 |
| **D** | Baselines (UniXcoder, CodeT5), Trainer, Contrastive loss | Feb 27-28, Mar 4, Mar 14 |
| **E** | Integration (main_train.py), GPU operations | Mar 7, ongoing |

---

## 🚨 Critical Path & Blockers

The **critical path** is:
```
Task 1.1 → Task 1.2 → Task 2.1 → Task 3.2 → Task 4.1
```

If any of these slip, everything downstream is delayed.

**Mitigation Strategies**:
1. **Person A sends 5 sample CPGs by Feb 17** — unblocks Person B early
2. **Persons C, D work in parallel** — they don't need real data to write model code
3. **Daily standups in team chat** — surface blockers immediately
4. **GPU runs are batched** — queue multiple experiments to maximize machine time

---

## 📞 Communication Protocol

- **Daily**: Quick check-in in team chat (Telegram/Slack/etc.)
- **Blockers**: Post immediately, don't wait
- **Handoffs**: Always include a clear "Definition of Done" checklist
- **GPU Runs**: Create RUN_CARD.md before asking Person E to run anything

---

## 🎯 Success Criteria

By March 19, we should have:
- [ ] Primary results: GNN vs UniXcoder vs CodeT5 on CoDET-M4 Python
- [ ] Ablation results: AST-only, GNN variants, node features
- [ ] Robustness results: Performance under code transformations
- [ ] Exploratory results: Hybrid detection analysis
- [ ] Contrastive learning results: With vs without pretraining
- [ ] All code documented and reproducible
- [ ] Analysis document ready for report writing

---

*Last updated: February 14, 2025*
