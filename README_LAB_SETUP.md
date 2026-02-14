# Lab Server Setup – Person E (The PhD)

This guide is for **Person E**, who runs heavy training on the **Lab Server**. Follow these steps to get the environment ready and launch full training runs.

---

## 1. Environment Setup

### Clone the repo

```bash
git clone <REPO_URL> LLM_Research
cd LLM_Research
```

*(Replace `<REPO_URL>` with your actual repository URL.)*

### Build the Docker container

Build the image using the project’s Dockerfile:

```bash
docker build -t llm-research:lab -f .devcontainer/Dockerfile .
```

If your team has added a **GPU-specific Dockerfile** at the repo root (e.g. `Dockerfile` or `Dockerfile.gpu`), use that instead:

```bash
docker build -t llm-research:lab -f Dockerfile .
```

Run the container with GPU access (required for training):

```bash
docker run --gpus all -it --rm -v $(pwd):/workspace llm-research:lab bash
```

*On some systems you may need `nvidia-docker` or `docker run --runtime=nvidia ...`. Ensure the image is based on a CUDA-enabled base (e.g. `nvidia/cuda`) if the default Dockerfile is CPU-only.*

---

## 2. GPU Check

Inside the container, confirm CUDA is visible to PyTorch:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

You should see `True`. To print the device name:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

---

## 3. Data Sync

The training pipeline expects the **Joern graph JSONs** under a `data/` directory. Person A may provide ~6,000 JSON files.

- **Location:** Place (or mount) the data so that the project has this layout:

  ```
  LLM_Research/
  └── data/
      └── graphs/
          └── train/     ← Put the ~6,000 JSON files here (e.g. 0.json, 1.json, …)
  ```

- **If copying from Person A:** Copy the entire `data/` folder (or at least `data/graphs/train/`) into the repo root on the Lab Server so that `data/graphs/train/*.json` exists.

- **If using a shared mount:** Mount the drive that contains `data/` so that inside the container the path `/workspace/data/graphs/train/` (or your working directory’s `data/graphs/train/`) contains the JSON files.

Training is invoked with `--data_dir data/graphs/train` by default; override with `--data_dir /path/to/graphs/train` if your layout differs.

---

## 4. Running Experiments

From the project root (inside the container or on the host with the same Python env), run a **full training run**:

```bash
python main_train.py --epochs 50 --batch_size 32 --device cuda
```

Optional: explicit data and checkpoint paths:

```bash
python main_train.py --epochs 50 --batch_size 32 --device cuda \
  --data_dir data/graphs/train \
  --checkpoint_dir checkpoints
```

Checkpoints will be written to `checkpoints/` (or the path given by `--checkpoint_dir`).

---

## 5. Troubleshooting

### OutOfMemoryError (OOM)

If you see **CUDA out of memory** or **OutOfMemoryError**:

1. **Reduce batch size** and rerun, e.g.:

   ```bash
   python main_train.py --epochs 50 --batch_size 16 --device cuda
   ```

   If it still OOMs, try `--batch_size 8` or `--batch_size 4`.

2. Reduce model or sequence length in code if the team has added such options (e.g. smaller `hidden_channels` or `max_seq_length`).

3. Ensure no other heavy GPU processes are running on the same device.

---

*For project structure and who owns which file, see [README_TEAM.md](README_TEAM.md).*
