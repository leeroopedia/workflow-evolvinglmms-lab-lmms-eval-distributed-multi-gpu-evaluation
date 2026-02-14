# Distributed Multi-GPU Evaluation with lmms-eval

> Run multimodal model evaluations across multiple GPUs in parallel, reducing wall-clock time from hours to minutes.

## Overview

### What is this?

A reference implementation and launch toolkit for running [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) evaluations across multiple GPUs simultaneously. Instead of evaluating thousands of benchmark samples on a single GPU, this workflow automatically splits the work across all available GPUs and combines the results.

### Why use this?

Large-scale model benchmarking (MME, MMMU, MMLU, etc.) can take hours on a single GPU. Distributed evaluation solves this by:

- **Splitting data across GPUs** — each GPU evaluates a fraction of the dataset
- **Padding requests for synchronization** — ensures FSDP/DDP compatibility with balanced workloads
- **Gathering results to rank 0** — collects all per-sample outputs for unified metric computation
- **Supporting large models** — tensor parallelism enables models too large for a single GPU

Without this workflow, you would either wait for serial evaluation or manually partition data and reassemble results.

### When to use this?

- Single-GPU evaluation is too slow for your benchmarking needs
- The model requires more VRAM than a single GPU provides
- You are evaluating against large benchmarks with thousands of samples
- CI/CD pipelines have time constraints for evaluation runs

**Example use cases:**
- Evaluating a 7B-parameter vision-language model across 8 GPUs on MME + MMMU
- Running nightly benchmark regression tests in CI with time budgets
- Evaluating a 72B model that requires tensor parallelism across 4+ GPUs

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPUs with CUDA support (2+ GPUs for distributed mode)
- [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-evolvinglmms-lab-lmms-eval-distributed-multi-gpu-evaluation.git
cd workflow-evolvinglmms-lab-lmms-eval-distributed-multi-gpu-evaluation
pip install -r requirements.txt
pip install lmms-eval
```

### Basic Usage

**2-GPU evaluation with Accelerate (recommended):**

```bash
accelerate launch --num_processes=2 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=12845056,attn_implementation=sdpa \
    --tasks mme \
    --batch_size 1 \
    --log_samples
```

**Using the launch script with config:**

```bash
python scripts/run_evaluation.py --config config/default.yaml
```

**Quick test (8 samples only):**

```bash
python scripts/run_evaluation.py --config config/default.yaml --limit 8
```

**Run the demo without GPUs:**

```bash
python scripts/demo_distributed.py --num_samples 50 --world_size 4
```

---

## Project Structure

```
workflow-evolvinglmms-lab-lmms-eval-distributed-multi-gpu-evaluation/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml              # Default 2-GPU configuration
│   └── multi_gpu_example.yaml    # 8-GPU multi-benchmark example
├── src/
│   ├── distributed/
│   │   ├── environment.py        # Process group setup (Accelerate/torchrun)
│   │   ├── sharding.py           # Round-robin data partitioning
│   │   ├── padding.py            # Request padding for FSDP/DDP sync
│   │   └── gathering.py          # Result collection via gather_object
│   ├── evaluation/
│   │   ├── evaluator.py          # Pipeline orchestrator
│   │   └── aggregation.py        # Metric aggregation with bootstrap stderr
│   └── utils/
│       ├── config.py             # YAML config loading
│       └── formatting.py         # Results table formatting
├── scripts/
│   ├── run_evaluation.py         # Main entry point with CLI
│   └── demo_distributed.py       # Simulated pipeline demo (no GPUs)
└── examples/
    ├── accelerate_2gpu.sh        # 2-GPU Accelerate launch
    ├── accelerate_8gpu.sh        # 8-GPU multi-benchmark launch
    ├── torchrun_4gpu.sh          # 4-GPU torchrun alternative
    └── quick_test.sh             # Fast validation with --limit
```

**Why this structure?** The codebase is organized by the distributed evaluation pipeline stages: `distributed/` contains the core multi-GPU primitives (environment, sharding, padding, gathering), `evaluation/` contains the orchestration and metric logic, and `utils/` provides configuration and formatting. This separation mirrors the six-step pipeline and makes each component independently understandable.

---

## Configuration

### YAML Configuration

```yaml
# config/default.yaml
model:
  name: "qwen2_5_vl"
  args:
    pretrained: "Qwen/Qwen2.5-VL-3B-Instruct"
    max_pixels: 12845056

evaluation:
  tasks: ["mme"]
  batch_size: 1
  limit: null    # null = all samples

distributed:
  backend: "accelerate"    # or "torchrun"
  num_gpus: 2
  timeout_seconds: 60000
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `distributed.backend` | Launch backend: `"accelerate"` or `"torchrun"` | `"accelerate"` |
| `distributed.num_gpus` | Number of GPU processes to launch | `2` |
| `distributed.timeout_seconds` | Process group timeout (seconds) | `60000` |
| `evaluation.tasks` | List of benchmark task names | `["mme"]` |
| `evaluation.batch_size` | Batch size per GPU | `1` |
| `evaluation.limit` | Per-rank sample limit (`null` = all) | `null` |
| `evaluation.log_samples` | Save per-sample outputs | `true` |

### CLI Overrides

Any config parameter can be overridden on the command line:

```bash
python scripts/run_evaluation.py \
    --config config/default.yaml \
    --num_gpus 8 \
    --tasks mmmu,mme \
    --batch_size 128 \
    --limit 16
```

---

## Detailed Usage

### Step-by-Step Pipeline

The distributed evaluation follows six stages:

#### 1. Distributed Environment Setup

The framework initializes a process group using either HuggingFace Accelerate or PyTorch torchrun. Environment variables `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` are set by the launcher.

```bash
# Accelerate (recommended)
accelerate launch --num_processes=N -m lmms_eval ...

# Torchrun (alternative)
torchrun --nproc_per_node=N -m lmms_eval ...
```

A generous timeout (default: 60,000 seconds) is set on the process group to prevent expiration during long evaluations.

#### 2. Data Sharding

Each GPU rank processes a disjoint subset of the evaluation dataset using interleaved (round-robin) sharding:

```
4 GPUs, 16 samples:
  Rank 0: samples [0, 4, 8, 12]
  Rank 1: samples [1, 5, 9, 13]
  Rank 2: samples [2, 6, 10, 14]
  Rank 3: samples [3, 7, 11, 15]
```

The `--limit` parameter applies to the total dataset, not per-rank.

#### 3. Request Padding

FSDP and DDP require all ranks to execute the same number of forward passes. When shards are uneven, shorter queues are padded with duplicate requests (results discarded later):

```python
numpad = max(counts_across_ranks) - this_rank_count
```

#### 4. Parallel Inference

Each rank independently runs its padded request list through the model. A synchronization barrier ensures all ranks complete before gathering.

#### 5. Result Gathering

Per-rank results are collected to rank 0 using `torch.distributed.gather_object()`:

```python
torch.distributed.gather_object(
    obj=per_rank_samples,
    object_gather_list=full_samples,  # [None]*world_size on rank 0
    dst=0,
)
```

#### 6. Metric Aggregation

Only rank 0 computes final metrics: mean scores, bootstrap standard errors (100,000 iterations), and group-level consolidation. Results are saved as JSON and printed as a formatted table.

### Advanced Options

**Dry run** — preview the generated command without executing:

```bash
python scripts/run_evaluation.py --config config/default.yaml --dry_run
```

**Tensor parallelism** — for models larger than one GPU's VRAM, use `device_map=auto`:

```bash
accelerate launch --num_processes=1 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Qwen/Qwen2.5-VL-72B-Instruct,device_map=auto \
    --tasks mme --batch_size 1
```

**Extra lmms-eval arguments** — pass additional flags after `--`:

```bash
python scripts/run_evaluation.py --config config/default.yaml -- --predict_only
```

---

## Development

### Running the Demo

The demo script simulates the distributed pipeline without GPUs:

```bash
python scripts/demo_distributed.py --num_samples 100 --world_size 8
```

### Running Tests

```bash
python -m pytest tests/
```

### Code Style

- Python type hints on all function signatures
- Docstrings following Google style
- PEP 8 naming conventions (snake_case for functions, PascalCase for classes)

---

## References

- [lmms-eval repository](https://github.com/EvolvingLMMs-Lab/lmms-eval) — source evaluation framework
- [HuggingFace Accelerate](https://huggingface.co/docs/accelerate) — distributed launch utility
- [PyTorch Distributed](https://pytorch.org/docs/stable/distributed.html) — distributed communication primitives

---

## License

This project is provided as a reference implementation. See the [lmms-eval repository](https://github.com/EvolvingLMMs-Lab/lmms-eval) for the original framework's license terms.
