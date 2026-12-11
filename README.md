<div align="center">

# 🏯 Hanok LLM 1.0

### Korean-first modular language model stack

🌐 **Languages:** [English](README.md) · [한국어](README.ko.md)

**A native PyTorch Transformer stack for Korean-language model research, training, inference, checkpointing, and data workflows.**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Transformers-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111827" alt="Transformers"/>
  <img src="https://img.shields.io/badge/Datasets-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111827" alt="Datasets"/>
  <img src="https://img.shields.io/badge/Windows%2011-0078D4?style=for-the-badge&logo=windows11&logoColor=white" alt="Windows 11"/>
  <img src="https://img.shields.io/badge/CUDA-12.x-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/License-See%20LICENSE-6B7280?style=for-the-badge" alt="License"/>
</p>

<img src="assets/svg/hanok-overview.svg" alt="Hanok LLM overview" width="100%"/>

<p>
  <b>33 Layers</b> · <b>1,280 Hidden</b> · <b>10 Heads</b> · <b>SwiGLU 5,881</b> · <b>1B Parameters</b>
</p>

**Repository:** [https://github.com/seoan1024/Hanok-LLM.git](https://github.com/seoan1024/Hanok-LLM.git)  
**Research base:** [https://github.com/seoan1024/Korean-llm.git](https://github.com/seoan1024/Korean-llm.git)

</div>

---

## 🤗 Hugging Face repositories

Hanok is organized across the following Hugging Face repositories:

| Repository | Purpose | Weight status |
|:-----------|:--------|:--------------|
| [`seoan1024/Hanok-LLM`](https://huggingface.co/seoan1024/Hanok-LLM) | Main Hanok model | No weights yet; main weights will be released after training completes |
| [`seoan1024/Hanok-LLM-Base`](https://huggingface.co/seoan1024/Hanok-LLM-Base) | Base variant | No weights yet |
| [`seoan1024/Hanok-LLM-Beta`](https://huggingface.co/seoan1024/Hanok-LLM-Beta) | Beta variant | No weights yet |

All three repositories currently provide project and model documentation only. The main Hanok model weights will be published as training progresses to completion. Until then, this GitHub repository provides the training, inference, evaluation, checkpoint, and export code; export commands require a checkpoint supplied by the user.

## ✦ What is Hanok?

Hanok LLM is built on the foundation of continuous research from the [Korean-llm](https://github.com/seoan1024/Korean-llm.git) project.  
It is a modular Korean language model stack for research and experimentation.

The entire system lives under a maintainable Python package (`src/hanok/`) with strict separation of concerns. Every major subsystem — model, data, training, inference, evaluation, export and monitoring — can be inspected, extended or replaced independently.

| Layer | Responsibility |
|:------|:---------------|
| **Model** | Native decoder-only Transformer (`KoreanLLM`) with RMSNorm, RoPE, SwiGLU, tied embeddings and KV cache |
| **Data** | Hugging Face dataset loading, Parquet caching, Korean-oriented field parsing and response-only SFT masking |
| **Training** | Pretrain → SFT orchestration, gradient accumulation, cosine schedule, checkpoint resume, optional GUI |
| **Inference** | Native `.pth` loading + temperature / top-k / top-p / repetition-penalty generation |
| **Evaluation** | Perplexity and a reproducible Korean multiple-choice regression benchmark |
| **Export** | Standard Transformers Llama bundle, llama.cpp GGUF, and Ollama model creation |
| **UI** | Optional real-time training monitor GUI |

> **Build a Korean LLM stack you can inspect and experiment with.**
> Native PyTorch. Explicit defaults. Local checkpoints. Practical Windows + CUDA workflow.

Trained model weights will be released once training is complete. Export commands convert a checkpoint supplied by the user.

---

## 🧠 Architecture in depth

<img src="assets/svg/architecture-ui.svg" alt="Hanok architecture" width="100%"/>

### Core configuration

| Parameter                    | Value                          | Notes |
|:-----------------------------|:------------------------------:|:------|
| Transformer blocks           | **33**                         | `n_layers` |
| Hidden dimension             | **1,280**                      | `dim` |
| Attention heads              | **10**                         | `n_heads` |
| Head dimension               | **128**                        | `dim // n_heads` |
| SwiGLU intermediate          | **5,881**                      | `intermediate_size` |
| Total parameters             | **1,000,000,000**              | tied embeddings, vocab 30,004 |
| Normalization                | **RMSNorm**                    | `eps=1e-6` |
| Positional encoding          | **RoPE**                       | θ = 10,000 |
| Residual style               | **Pre-norm**                   | Attention & FFN |
| Embedding / output           | **Tied weights**               | `output.weight = embed.weight` |
| KV cache                     | **Supported**                  | Per-layer, detached |
| Default training seq length  | **1,024**                      | `TrainingConfig.max_seq_len`; configurable |
| Direct model constructor     | **4,096**                      | `KoreanLLM(max_seq_len=4096)` default RoPE table length |
| Training / CLI context       | **1,024**                      | Training, inference, evaluation, and export defaults |
| Model vocabulary             | **30,004**                     | Model vocabulary size; tokenizer vocabulary must not exceed this |
| Total parameter count        | **1,000,000,000** (1B)         | 1B decoder-only Transformer with tied embeddings |

The sequence limit is the RoPE table length allocated for that model instance, not a fixed architecture-wide ceiling. The `KoreanLLM` constructor defaults to 4,096 tokens, while the training and CLI loading paths default to 1,024; pass a larger `--max-seq-len` to configure a longer context. Generation counts the prompt and new tokens together, truncates an overlong prompt from the left, and stops at the configured context limit. Context lengths above 1,024 are configurable but are not the default training length and have not been validated for quality here; memory use also grows with sequence length.

### Building blocks

**RMSNorm**  
Root-mean-square normalization without mean centering. Lightweight and stable for deep residual stacks.

**RoPE (Rotary Positional Embeddings)**  
Applied to both queries and keys. Precomputed cosine/sine tables are registered as buffers and sliced by absolute position (supports KV-cache incremental decoding).

**Attention**  
- Multi-head self-attention with `F.scaled_dot_product_attention`  
- Causal masking by default (`is_causal=True` when no external mask is given)  
- Optional external attention mask  
- KV cache concatenation along the sequence dimension for efficient generation

**SwiGLU Feed-Forward**  
Three linear projections (`w1`, `w2`, `w3`) with no bias:  
`w2(SiLU(w1(x)) * w3(x))`. Intermediate size is 5,881. Total parameter count is 1,000,000,000 (1B) with tied input/output embeddings and 30,004 vocabulary size.

**TransformerBlock**  
Pre-norm residual:  
`x = x + Attention(RMSNorm(x))`  
`x = x + SwiGLU(RMSNorm(x))`

**KoreanLLM**  
- Embedding → 33 × TransformerBlock → final RMSNorm → tied output projection
- Weight initialization: normal(std=0.02) for Linear and Embedding  
- Training path uses `torch.utils.checkpoint` (non-reentrant) for memory efficiency  
- Loss: token-level cross-entropy with `ignore_index=-100`, reduced by valid target count (handles empty-target batches safely)

### Design philosophy

The architecture deliberately stays close to modern decoder-only practices (RMSNorm + RoPE + SwiGLU + tied embeddings) while remaining fully transparent. There are no opaque custom CUDA kernels or closed-source components — every tensor operation is visible in pure PyTorch.

---

## ⚡ Training stack

<img src="assets/svg/training-ui.svg" alt="Training pipeline" width="100%"/>

### Default `TrainingConfig`

```text
stage                      auto | pretrain | sft
batch_size                 4
accumulation_steps         8          # effective batch = 32
learning_rate              5e-4
sft_learning_rate          3e-4
warmup_steps               1,000
scheduler                  Cosine
weight_decay               0.1
max_steps                  100,000    # manual-stage default
pretrain_steps             100,000
sft_steps                  10,000
eval_interval              5,000
max_seq_len                1024
num_workers                4          # SFT; pretraining forces 0 for packing
use_bfloat16               True
use_8bit_optimizer         True       # AdamW8bit → AdamW fallback
validation_split           0.02
validation_batches         32
enable_gui                 True
seed                       42
checkpoint_dir             checkpoints
force_redownload           False
stream_datasets            False
samples_per_dataset        None
resume_from_checkpoint     None
```

### Training stages

```text
                    ┌──────────────────┐
                    │   DATA SOURCES   │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │ CACHE / PARQUET  │
                    └────────┬─────────┘
                             │
                 ┌───────────▼───────────┐
                 │       PRETRAIN        │
                 │ Web + Wiki + GSM8K-Ko 믹스 │
                 │  (100k steps default) │
                 └───────────┬───────────┘
                             │ checkpoint
                 ┌───────────▼───────────┐
                 │          SFT          │
                 │ BCCard + KoAlpaca + AI Hub + Hanok │
                 │ (10k steps default)   │
                 │ response-only labels  │
                 └───────────┬───────────┘
                             │
                    ┌────────▼────────┐
                    │  NATIVE .PTH    │
                    └─────────────────┘
```

- **`auto` mode**: runs full pretraining first, then starts SFT from the latest pretrain checkpoint (fresh optimizer & schedule for SFT).  
- **Checkpoint resume**: supported for both stages.  
- **SFT label masking**: only response tokens contribute to the loss; prompt tokens are set to `-100`.  
- **Pretraining packing**: document tokens are joined and every complete 1,024-token block is emitted; only the incomplete tail carries into the next batch, so long documents cannot grow the buffer indefinitely. Batches containing only short documents can be empty until a full block is available.
- **SFT updates**: rank-64 LoRA adapters (alpha 128) train while the pretrained base weights stay frozen. Native checkpoints retain the adapters; HF export merges them into the base layers.
- **Validation**: pretraining holds out row groups near the 2% target, so the actual fraction depends on row-group sizes; a single row group stays in training and skips validation. SFT uses a seeded 2% random split. Evaluated every `eval_interval` steps (up to `validation_batches`).
- **GUI**: optional real-time monitor (`enable_gui=True` by default; disable with `--no-gui`). On macOS it is automatically disabled because Tkinter must run on the main thread. The standalone `infer` command still generates from one supplied prompt per invocation.
- **Small pretraining datasets**: when only one Parquet row group is available, validation is skipped and that group stays in training. Pretraining uses `num_workers=0` so the sequence-packing collator retains its token buffer across batches. Training stops with a clear error if an epoch produces no usable token blocks.

### Optimizer & scheduler

- Primary: **AdamW8bit** (bitsandbytes) when available  
- Fallback: standard **AdamW**  
- Learning-rate schedule: **Cosine annealing with linear warmup** (1,000 steps)

### Memory & precision

- BF16 autocast on CUDA when `use_bfloat16=True`  
- Gradient checkpointing active during training  
- Pin memory for DataLoader on CUDA devices
- SFT uses rank-64 LoRA adapters (alpha 128) while keeping the pretrained base frozen.

---

## 🖥️ Validated workstation

<img src="assets/svg/windows11-5090-ui.svg" alt="Windows 11 + RTX 5090 profile" width="100%"/>

| Component     | Recommended profile                                      |
|:--------------|:---------------------------------------------------------|
| OS            | **Windows 11**                                           |
| GPU           | **RTX 5090 Laptop GPU** (observed with current settings) |
| VRAM          | **About 15 GB used** (current settings; varies by run) |
| System RAM    | **24 GB or more** |
| CPU           | High-performance multi-core                              |
| Python        | **3.10+** (documented on 3.11)                           |
| Precision     | **BF16** on supported CUDA hardware                      |
| Storage       | Fast SSD (datasets + checkpoints grow quickly)           |

> **Memory note**
> The current setup has been observed using about 15 GB of VRAM during training. Usage varies with GPU, batch size, sequence length, optimizer state, CUDA allocation state, and whether you are training or running inference; LoRA SFT has a different memory profile.
> Longer sequences or larger effective batches will require more VRAM or reduced accumulation.

> Default pretraining processes about **3.28 billion input tokens** (`100,000 updates × batch 4 × accumulation 8 × sequence length 1,024`). A complete 1B-model run on one RTX 5090 Laptop GPU may take **3–5 days or longer**; this is a rough estimate, not a throughput guarantee. For a practical first full run, edit the architecture size constants to target roughly 150M–300M parameters, then scale up. Current observed VRAM use is about 15 GB.

---

## 🧪 Validation & roadmap status

<img src="assets/svg/status-ui.svg" alt="Validation status" width="100%"/>

| Claim                                              | Status |
|:---------------------------------------------------|:------:|
| Validation environment                              | RTX 5090 Laptop GPU |
| Model construction and native inference code        | Included |
| Training, checkpoint, and resume code               | Included |
| Automated test suite included                      | No     |
| Model Card & Data Card included                    | ✅     |
| Research and experimentation focus                 | ✅     |
| Trained weights and benchmark results              | To be released after training |
| Transformers Llama export code                     | ✅ Included |
| llama.cpp GGUF / Ollama export code                | ✅ Included; external tools required |
| Official Korean quality benchmark results          | Not run |

---

## 🧩 Technology stack

<img src="assets/svg/stack-ui.svg" alt="Technology stack" width="100%"/>

| Category          | Libraries / tools                                      |
|:------------------|:-------------------------------------------------------|
| Core              | Python 3.10+, PyTorch 2.x                              |
| Tokenization      | Hugging Face Transformers (`EleutherAI/polyglot-ko-1.3b`) |
| Data              | Hugging Face Datasets, PyArrow, Pandas                 |
| Optimization      | bitsandbytes (optional 8-bit AdamW)                    |
| Monitoring        | matplotlib + optional GUI monitor                      |
| Packaging         | setuptools, `pyproject.toml`, CLI entrypoint `hanok`   |

---

## 📦 Project structure

```text
Hanok-LLM/
├── src/hanok/
│   ├── model/
│   │   └── architecture.py          # KoreanLLM (RMSNorm · RoPE · SwiGLU · KV cache)
│   ├── data/
│   │   └── legacy.py                # DatasetManager, LocalKoreanDataset, collate, Parquet cache
│   ├── training/
│   │   ├── config.py                # TrainingConfig dataclass (all defaults)
│   │   ├── trainer.py               # Main orchestration (auto / pretrain / sft)
│   │   ├── optimizer.py             # AdamW / AdamW8bit selection
│   │   ├── scheduler.py             # Cosine + warmup
│   │   ├── checkpoint.py            # Save / load / find_latest
│   │   └── reproducibility.py       # Seed & distributed helpers
│   ├── inference/
│   │   ├── loader.py                # Checkpoint + tokenizer loading
│   │   └── generation.py            # Autoregressive generation with KV cache
│   ├── evaluation/
│   │   ├── perplexity.py
│   │   ├── benchmark.py
│   │   └── benchmark_ko.jsonl       # local sanity suite, not an official score
│   ├── export/
│   │   ├── huggingface.py           # Map Hanok weights to standard Transformers Llama
│   │   └── ollama.py                # llama.cpp GGUF conversion, Modelfile and Ollama creation
│   ├── ui/
│   │   └── monitor.py               # Optional training GUI
│   └── cli.py                       # `hanok` entrypoint (train / infer)
├── assets/svg/                      # README visual kit
├── MODEL_CARD.md
├── DATA_CARD.md
├── CONTRIBUTING.md
├── SECURITY.md
├── pyproject.toml
└── requirements.txt
```

---

## 🛠️ Installation and execution

### macOS (Apple Silicon)

```bash
python3 --version                 # Python 3.10+
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
hanok --help
```

When MPS is available, training and inference select it automatically. Use `--device mps` for inference when you want to make the choice explicit.

### Windows 11

```powershell
# 1. Create / activate a Python 3.10+ environment
python --version

# 2. Install PyTorch with the CUDA build that matches your driver
#    → https://pytorch.org (select CUDA version carefully)

# 3. Install the project in editable mode
python -m pip install -e .

# 4. Optional: 8-bit optimizer support
python -m pip install -e ".[8bit]"

# 5. Verify the CLI is available
hanok --help
```

Check CUDA before training:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Dependencies (from `requirements.txt` / `pyproject.toml`)

```text
torch
transformers
datasets
safetensors
bitsandbytes          # optional, for 8-bit AdamW
pyarrow
pandas
requests
tqdm
matplotlib
```

---

## 🎯 Quick start

### SFT (start from a pretrained checkpoint)

```powershell
hanok train --stage sft --lora-rank 64 --resume-from-checkpoint checkpoints/pretrain/hanok_llm_100000.pth --checkpoint-dir checkpoints/sft --max-steps 30000 --no-gui
```

The default SFT run combines `BCCard/gemma-4-31B-korean-on-policy-150k`, `beomi/KoAlpaca-v1.1a`, one pinned shard of AI Hub daily multi-session conversations, and the bundled Hanok identity/sanity examples. The 87-row identity set covers model role, capabilities, memory, tool access, uncertainty, and style-following. The 78-row mixed-domain sanity set adds science, math, language, writing, planning, safety, environment, food, and introductory programming examples; it is repeated four times. AI Hub terms and access conditions apply to the third-party mirror. SFT stops if any configured dataset fails to load. For multi-turn rows, preceding turns are masked context and the last user's first following assistant answer is trained. To select datasets explicitly, repeat `--dataset` (specifying it replaces the default SFT list):

```bash
hanok train --stage sft \
  --lora-rank 64 \
  --resume-from-checkpoint checkpoints/pretrain/hanok_llm_100000.pth \
  --max-steps 30000 \
  --dataset BCCard/gemma-4-31B-korean-on-policy-150k \
  --dataset beomi/KoAlpaca-v1.1a \
  --no-gui
```

### Pretraining

```powershell
hanok train --stage pretrain --checkpoint-dir checkpoints/pretrain --no-gui
```

For a small configuration check, limit both the dataset and the number of steps:

```bash
hanok train --stage pretrain --dataset eliceai/korean-webtext-edu --samples-per-dataset 32 --max-steps 1 --no-gui
```

### Auto pipeline (pretrain → SFT)

```powershell
hanok train --no-gui
```

The automatic path first completes pretraining (or resumes the latest pretrain checkpoint), then starts SFT from that checkpoint with a fresh optimizer and learning-rate schedule when no SFT checkpoint exists. If an SFT checkpoint is present, it resumes that SFT run.
To start a clean training run, remove or rename existing `checkpoints/pretrain` and `checkpoints/sft` directories.

To run SFT directly from a pretraining checkpoint:

```powershell
hanok train --stage sft --lora-rank 64 `
  --resume-from-checkpoint checkpoints/pretrain/hanok_llm_100000.pth `
  --checkpoint-dir checkpoints/sft `
  --max-steps 30000 --no-gui
```

### Useful training flags

| Flag                        | Description                                      |
|:----------------------------|:-------------------------------------------------|
| `--stage {auto,pretrain,sft}` | Training stage                                 |
| `--dataset REPOSITORY[:CONFIG]` | Add an explicit dataset; repeat for multiple datasets |
| `--no-gui`                  | Disable the optional training monitor            |
| `--stream-datasets`         | Stream instead of full download; requires `--samples-per-dataset` |
| `--samples-per-dataset N`   | Limit examples per dataset (required for streaming) |
| `--max-steps N`             | Override max training steps                      |
| `--batch-size N`            | Override batch size                              |
| `--max-seq-len N`           | Set the RoPE context and training sequence length (default: 1,024) |
| `--lora-rank N`             | SFT LoRA rank (default: 64)                      |
| `--resume-from-checkpoint`  | Path or `latest`                                 |
| `--checkpoint-dir PATH`     | Directory for checkpoint saves and lookup (default: `checkpoints`) |
| `--force-redownload`        | Re-download datasets                             |

---

## 💬 Inference

```powershell
hanok infer `
  --checkpoint checkpoints/pretrain/hanok_llm_10000.pth `
  --prompt "안녕하세요. 너는 누구니?" `
  --max-tokens 128
```

On macOS, the equivalent multiline command is:

```bash
hanok infer \
  --checkpoint checkpoints/pretrain/hanok_llm_10000.pth \
  --prompt "안녕하세요. 너는 누구니?" \
  --max-tokens 128 \
  --device mps
```

Pretraining checkpoints can also generate text. They are trained for next-token continuation rather than instruction following, so use `--prompt-format raw`:

```bash
hanok infer \
  --checkpoint checkpoints/pretrain/hanok_llm_10000.pth \
  --prompt "한옥은 한국의 전통 가옥으로" \
  --prompt-format raw \
  --max-tokens 128
```

### Generation controls

| Flag                    | Default | Description                              |
|:------------------------|:-------:|:-----------------------------------------|
| `--temperature`         | 0.6     | Softmax temperature (> 0 required)       |
| `--top-k`               | 40      | Keep only top-k logits                   |
| `--top-p`               | 0.95    | Nucleus sampling                         |
| `--repetition-penalty`  | 1.3     | Penalize already-generated tokens        |
| `--max-seq-len`         | 1024    | Context window used at load time         |
| `--device`              | auto    | `cuda` / `mps` / `cpu`                   |
| `--prompt-format`       | `qa`    | `qa` for SFT-style prompts, `raw` for pretraining continuation |
| `--greedy`              | off     | Disable sampling and choose the highest-probability token each step |

### How generation works

1. Prompt is wrapped in the instruction format:  
   `### 질문: {prompt}\n### 응답:\n`
2. Tokens are generated autoregressively with a **KV cache**.
3. With sampling enabled: temperature scaling → optional top-k filtering → softmax → optional top-p nucleus filtering → multinomial sampling. With `--greedy`, the highest-probability token is selected directly.
4. Repetition penalty is applied to previously seen tokens.
5. Stops on EOS or when the sequence length safety limit is reached.
6. Only the text after `### 응답:` is returned.

---

## 🗂️ Data sources & pipeline

### Default datasets

| Stage       | Dataset                    | Config              | Split | Notes |
|:------------|:---------------------------|:--------------------|:------|:------|
| Pretraining | `eliceai/korean-webtext-edu` | Pinned revision `c949654b` · `data-*-of-00018.arrow` | train | Educationally filtered Korean web text |
| Pretraining | `wikimedia/wikipedia`      | `20231101.ko`       | train | Korean Wikipedia dump |
| Pretraining | `kuotient/gsm8k-ko`        | default             | train | Korean translated GSM8K math dataset |
| SFT         | `BCCard/gemma-4-31B-korean-on-policy-150k` | default | train | Instruction/output fields; quality depends on upstream generation |
| SFT         | `beomi/KoAlpaca-v1.1a` | default | train | Korean instruction/output examples |
| SFT         | `mkd-chanwoo/aihub_conversation` | Pinned revision `c1f42ab` · one JSONL shard | train | Everyday Korean multi-session conversations; AI Hub terms apply |
| SFT         | Local Hanok identity examples | local             | train | Varied identity, capability, tool, uncertainty, and style-following examples; used once |
| SFT         | Local Hanok sanity curriculum | local             | train | 78 mixed-domain examples, repeated 4 times; not independently fact-checked |

**Tokenizer:** `EleutherAI/polyglot-ko-1.3b`  
A dedicated pad token `<|pad|>` is added when the tokenizer does not already provide a distinct pad token.

### Data handling details

- Hugging Face downloads are cached under `./datasets/cache`.
- Downloaded rows are stored as **Parquet** and recorded in a manifest.
- Field parsing supports multiple common schemas:  
  `text` / `content` / `document` / `body`,  
  `instruction` / `input` / `output`,  
  `question` / `response`, `question` / `answer`, `prompt` / `response`, role/content conversation arrays, and ChatML.
- **SFT mode** masks the prompt portion; only response tokens contribute to the loss. Multi-turn rows retain preceding turns as context and supervise the first assistant answer after the final user turn; other assistant turns in that row are not targets.
- EOS is appended; PAD positions are ignored via `ignore_index=-100`.
- Optional streaming and `samples_per_dataset` limits are available for rapid iteration.

> Always verify the original dataset licenses and terms of use before training.  
> This repository does not redistribute or re-license third-party data.

---

## 📤 Checkpoint export & evaluation

Export a Hanok checkpoint to the standard Transformers `LlamaForCausalLM` format:

```powershell
hanok export --checkpoint checkpoints/sft/hanok_llm_05000.pth --format hf --output exports/hanok-hf

# GGUF conversion (requires an existing llama.cpp checkout)
$llamaCppDir = Read-Host "Enter the absolute path to your llama.cpp checkout"
hanok export --checkpoint checkpoints/sft/hanok_llm_05000.pth --format gguf `
  --output exports/hanok-f16.gguf --llama-cpp-dir $llamaCppDir

# Quantize and register in Ollama (requires llama-quantize and Ollama)
hanok export --checkpoint checkpoints/sft/hanok_llm_05000.pth --format ollama `
  --output exports/hanok-f16.gguf --llama-cpp-dir $llamaCppDir `
  --quantization Q4_K_M --ollama-name hanok:latest
```

Load the HF folder with `AutoModelForCausalLM.from_pretrained("exports/hanok-hf")`. GGUF/Ollama export runs external `llama.cpp` and optional quantization tools. Ollama has no `deploy` command: the export command registers the model with `ollama create`; run it with `ollama run hanok:latest`.

If you create the Modelfile without the combined export command, use:

```powershell
ollama create hanok:latest -f exports/hanok-f16.Modelfile
ollama run hanok:latest
```

Run `hanok evaluate --checkpoint ...` to evaluate the bundled 15-question Korean multiple-choice suite and three Korean free-response prompts with deterministic generation. The JSON report includes accuracy, answer format rate, Hangul ratio, repeated-token ratio, empty-response rate, choice-letter perplexity, and every generated response. Choice-letter perplexity only describes this small test format and is not comparable to training validation loss. This is a regression check, not an official or comprehensive Korean capability benchmark.

Trained weights will be released once training is complete. Hanok initializes from scratch; export does not add pretrained Llama knowledge or improve a checkpoint's quality. Results depend on the training data and training budget.

---

## 🔬 Model Card & Data Card

| Document | Purpose |
|:---------|:--------|
| [`MODEL_CARD.md`](MODEL_CARD.md) | Architecture summary, intended use, limitations, tokenizer notes |
| [`DATA_CARD.md`](DATA_CARD.md)   | Dataset sources, preprocessing behavior, reproducibility caveats |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to contribute |
| [`SECURITY.md`](SECURITY.md)     | Security reporting process |

---

## 🧭 Design principles

1. **Inspectability** — every layer is ordinary PyTorch; no black-box kernels.
2. **Explicit defaults** — training hyperparameters are declared in one place (`TrainingConfig`).
3. **Local-first** — checkpoints are native `.pth` files you can load without a remote registry.
4. **Windows + CUDA practicality** — the documented path is a real workstation workflow, not a theoretical Linux-only lab.
5. **Clear scope** — this repository provides implementation code; trained weights will be released after training completes, and benchmark results are not yet included.

---

## 📜 License

See [`LICENSE`](LICENSE) for the repository license.  
Third-party datasets, tokenizers and dependencies carry their own terms. Always review them before any commercial use.

---

<div align="center">

### 🏯 HANOK · KOREAN LLM ENGINEERING

**Inspectable architecture · Practical training · Native inference · Windows/CUDA workflow · Research and experimentation**

**Repo:** [Hanok-LLM](https://github.com/seoan1024/Hanok-LLM.git) · **Research base:** [Korean-llm](https://github.com/seoan1024/Korean-llm.git)

<img src="assets/svg/hanok-overview.svg" alt="Hanok closing panel" width="100%"/>

</div>
