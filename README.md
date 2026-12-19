# Shakti Mini GPT — Own LLM from Scratch (Phase 1)

**Tactical Martial Arts & Physical Fitness Goddess AI** — built 100% from scratch in PyTorch following the exact stages used by modern LLMs:
1. **Byte-Level BPE Tokenizer** from scratch (`tokenizer/`)
2. **Modern GPT-Style Transformer** (`model/`): RMSNorm, Rotary Positional Embeddings (RoPE), SwiGLU FFN, Multi-Head Causal Self-Attention (`F.scaled_dot_product_attention`), tied embeddings, and KV-cached autoregressive generation
3. **Legal Pretraining + Curated Goddess SFT & DPO Datasets** (`data/`)
4. **3-Stage Training Pipeline** (`train/`): Causal LM Pretraining -> SFT (assistant-only loss masking) -> DPO (`beta=0.1`)
5. **100% Offline Local Chat App** (`inference/chat_cli.py`, `inference/web_app.py`, `run_chat.bat`)
6. **1-Click Google Colab T4 GPU Notebook** (`colab/Train_Shakti_Mini_GPT_25M.ipynb`) for full `v1_25m` (28.32M parameters) training

## v0.2 — Fluent Offline Shakti Goddess AI (Recommended for Daily Use)

Want fluent, smart, real-world Martial Arts & Fitness answers 100% offline on an 8 GB CPU PC?
We expanded the Tactical Martial Arts & Fitness dataset to **2,085 clean Q&A pairs** (`data/sft_goddess_v2.jsonl`) and built a one-click free Google Colab T4 GPU fine-tuning notebook for **Qwen2.5-0.5B-Instruct**:

1. **Open in Google Colab (Free T4 GPU):** [Finetune_Goddess_Qwen25_05B.ipynb](https://colab.research.google.com/github/shrindev/shaktiminigpt/blob/main/colab/Finetune_Goddess_Qwen25_05B.ipynb)
2. Click **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all** (~12–15 minutes).
3. Download `goddess_qwen25_05b.zip`, unzip it into `checkpoints/goddess_qwen25_05b/`, and double-click **`run_chat.bat`** — it automatically detects and launches your fluent offline Goddess AI!

---

## Model Configurations

| Preset | Parameters | Layers | d_model | Heads | d_ff | Context | Vocab | Size (fp16 / fp32) | Purpose |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mini` | **3,688,704 (3.69M)** | 4 | 256 | 8 | 688 | 256 | 2,048 | 7.0 MB / 14.1 MB | Fast local CPU verification |
| `v1_25m` | **28,320,256 (28.32M)** | 8 | 512 | 8 | 1,280 | 512 | 8,192 | 54.0 MB / 108.0 MB | Target v1 model (Colab T4 GPU) |

## Folder Structure

```text
own-llm-goddess/
├── model/
│   ├── config.py          # ShaktiConfig + mini (3.69M) & v1_25m (28.32M) presets
│   └── transformer.py     # RMSNorm, RoPE, SwiGLU, SDPA Attention, KV-cache generation
├── tokenizer/
│   ├── bpe.py             # From-scratch Byte-Level BPE tokenizer (JSON save/load)
│   └── train_bpe.py       # CLI tokenizer trainer + roundtrip check
├── data/
│   ├── prepare_pretrain.py # Original tactical/fitness corpus + optional HF open-text streaming
│   ├── sft_goddess.jsonl  # 165 curated Goddess Q&A pairs with strict injury-stop rules
│   └── dpo_goddess.jsonl  # 55 chosen vs. rejected safety & discipline preference pairs
├── train/
│   ├── pretrain.py        # Stage 1: Causal LM pretraining (AdamW, cosine LR, grad clip)
│   ├── sft.py             # Stage 2: SFT with prompt tokens masked (-100)
│   └── dpo.py             # Stage 3: DPO with frozen reference model (beta=0.1)
├── inference/
│   ├── chat_cli.py        # Interactive & single-prompt offline terminal chat
│   └── web_app.py         # Offline dark/gold local web chat UI (zero external CDNs)
├── colab/
│   └── Train_Shakti_Mini_GPT_25M.ipynb  # 1-click Colab T4 GPU training & export notebook
├── checkpoints/           # Saved model checkpoints (.pt)
├── run_chat.bat           # One-click Windows launcher for local offline chat
└── requirements.txt
```

## Run the included trained mini model (no training needed)

The repo ships the trained `mini` checkpoint `checkpoints/dpo_mini.pt` (after Pretrain -> SFT -> DPO) and `tokenizer/tokenizer.json`.

```bash
pip install torch numpy

# Windows: double-click run_chat.bat  (opens http://127.0.0.1:7860)
# Or from a terminal:
python inference/web_app.py --checkpoint checkpoints/dpo_mini.pt --tokenizer tokenizer/tokenizer.json
python inference/chat_cli.py --checkpoint checkpoints/dpo_mini.pt --tokenizer tokenizer/tokenizer.json
```

Note: the `mini` model is a 3.69M-parameter pipeline test. It learned the Goddess style and safety phrases, but its sentences are not fluent yet. Fluent answers come from the `v1_25m` (28.32M) run in the Colab notebook.

Full 28.32M training on a free Colab T4 GPU: [open the notebook in Colab](https://colab.research.google.com/github/shrindev/shaktiminigpt/blob/main/colab/Train_Shakti_Mini_GPT_25M.ipynb)

## Quick Start (Local CPU Pipeline)

```bash
# 1. Generate pretraining corpus
python data/prepare_pretrain.py

# 2. Train Byte-Level BPE tokenizer
python -m tokenizer.train_bpe --vocab-size 2048 --output tokenizer/tokenizer.json

# 3. Stage 1: Pretrain mini model
python train/pretrain.py --config mini --steps 200 --batch-size 16 --out checkpoints/pretrain_mini.pt

# 4. Stage 2: Supervised Fine-Tuning (SFT)
python train/sft.py --checkpoint checkpoints/pretrain_mini.pt --out checkpoints/sft_mini.pt

# 5. Stage 3: Direct Preference Optimization (DPO)
python train/dpo.py --checkpoint checkpoints/sft_mini.pt --out checkpoints/dpo_mini.pt

# 6. Chat locally (CLI or Offline Web UI)
python inference/chat_cli.py --checkpoint checkpoints/dpo_mini.pt
python inference/web_app.py --checkpoint checkpoints/dpo_mini.pt
```

## Safety & Injury-Stop Principles
This model is aligned for disciplined, protective tactical martial arts & fitness coaching:
- Stop immediately on sharp joint pain, chest pain, dizziness, numbness, or wheezing/asthma flares.
- Prioritize situational awareness, de-escalation, and safe escape over street-fight ego.
