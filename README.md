# Rectrices: Code Release

This repository contains the core experiment scripts for **Rectrices**, a data-efficient method for recovering missing vocabulary in speculative decoding.

## Directory Structure

```
rectrices/
├── prepare_datasets.py         # Download + format evaluation/training datasets
├── train_tail.py               # Train a tail sidecar (Component B)
├── eval_tail.py                # End-to-end evaluation (τ_acc / tok/s / V_miss)
├── verify_vmiss_step_level.py  # Step-level V_miss measurement (baseline)
├── ea_model_patched.py         # One-file EAGLE3 patch (return_trace + V_miss tracking)
├── requirements.txt
├── README.md
├── models/                     # (user-provided) target + drafter weights
│   ├── Llama-3.1-8B-Instruct/
│   ├── EAGLE3-LLaMA3.1-Instruct-8B/
│   ├── Qwen3-4B/
│   └── Qwen3-4B_eagle3/
├── datasets/                   # (user-prepared) evaluation/training data
│   ├── medqa/
│   ├── chinese/
│   ├── korean/
│   ├── spanish/
│   └── mt_bench/
├── EAGLE/                      # Modified EAGLE3 inference framework
│   └── eagle/model/ea_model.py # (one-file patch: return_trace + V_miss tracking)
├── checkpoints/                # (output) trained tail weights
└── results/                    # (output) evaluation JSONs
```

## Prerequisites

### Environment

```bash
conda create -n eagle python=3.11
conda activate eagle
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate datasets safetensors tqdm
```

### Models

Download target models and EAGLE3 drafters:

```bash
mkdir -p models

# Llama-3.1-8B-Instruct (target, ~15GB)
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --local-dir models/Llama-3.1-8B-Instruct

# EAGLE3 Llama drafter (~800MB)
huggingface-cli download yuhuili/EAGLE3-LLaMA3.1-Instruct-8B --local-dir models/EAGLE3-LLaMA3.1-Instruct-8B

# Qwen3-4B (target, ~7.6GB)
huggingface-cli download Qwen/Qwen3-4B --local-dir models/Qwen3-4B

# EAGLE3 Qwen3 drafter (~400MB)
huggingface-cli download yuhuili/EAGLE3-Qwen3-4B --local-dir models/Qwen3-4B_eagle3
```

**Note:** If the EAGLE3 drafter only provides `pytorch_model.bin`, convert it:
```python
import torch
from safetensors.torch import save_file
state = torch.load("models/EAGLE3-LLaMA3.1-Instruct-8B/pytorch_model.bin", map_location="cpu")
save_file(state, "models/EAGLE3-LLaMA3.1-Instruct-8B/model.safetensors")
```

### EAGLE Framework

```bash
git clone https://github.com/SafeAILab/EAGLE.git EAGLE
# Apply the one-file patch (adds return_trace and V_miss tracking to eagenerate):
cp ea_model_patched.py EAGLE/eagle/model/ea_model.py
```

### Datasets

Each dataset directory should contain:
- `{name}_train_1000.jsonl` — 1000 training samples (conversations format)
- `{name}_test_200.jsonl` — 200 held-out test samples (conversations format)

Conversations format:
```json
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
```

For MT-Bench, only `question.jsonl` (80 prompts) is needed:
```json
{"question_id": "...", "category": "...", "turns": ["prompt text"]}
```

## Usage

All scripts auto-resolve paths relative to their own location (or set `RECTRICES_BASE` env var to override).

### Step 1: Measure Baseline V_miss

Quantify how often the EAGLE3 drafter's sub-vocabulary causes rejections:

```bash
# Llama on Chinese (n=200, GPU 0)
python verify_vmiss_step_level.py --model llama --datasets chinese --max-questions 200 --gpu 0

# Llama on all datasets
python verify_vmiss_step_level.py --model llama --datasets mt_bench medqa chinese korean spanish --max-questions 200 --gpu 0
```

Output: per-dataset V_miss%, baseline τ_acc, tok/s.

### Step 2: Train Tail Sidecar

Train a lightweight tail to cover missing vocabulary:

```bash
# Plain low-rank tail (r=128, 12.8M params)
python train_tail.py --model llama --data chinese --tail-type plain --rank 128 --epochs 10 --lr 4e-4 --batch-size 2 --gpu 0

# TT tail (r=512, alpha=128, 4.0M params — Pareto-optimal)
python train_tail.py --model llama --data chinese --tail-type tt --rank 512 --tt-rank 128 --epochs 10 --lr 4e-4 --batch-size 2 --gpu 0
```

Checkpoints are saved to `checkpoints/{model}_{data}_{type}_r{rank}/`.

### Step 3: Evaluate with Tail

Measure end-to-end τ_acc improvement:

```bash
# Evaluate trained tail
python eval_tail.py --model llama --data chinese --tail-dir checkpoints/llama_chinese_plain_r128 --max-questions 200 --gpu 0
```

Output: τ_acc (with +1 bonus token), tok/s, V_miss% (should be 0% with tail).

## Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Target model (`llama` or `qwen3`) | required |
| `--data` | Dataset name | required |
| `--tail-type` | Architecture: `plain`, `tt`, `tucker` | `plain` |
| `--rank` | Low-rank dimension | 64 |
| `--tt-rank` | TT bond dimension (alpha, for `tt` type) | 128 |
| `--epochs` | Training epochs | 10 |
| `--lr` | Learning rate | 4e-4 |
| `--batch-size` | Training batch size | 2 |
| `--max-questions` | Number of eval questions | 50 |
| `--gpu` | GPU device index | 0 |


## Hardware Requirements

- Minimum: 1x GPU with ≥40GB VRAM (A100/H100/H800)
- Recommended: 2x GPUs (run eval + train in parallel)
- Llama-3.1-8B inference: ~20GB VRAM; Qwen3-4B: ~12GB VRAM

## Citation

If you find this code useful, please cite our paper (citation will be added upon publication).
