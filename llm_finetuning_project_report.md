# Project Report: Fine-Tuning Open LLMs for Support-Ticket Classification

**Team:** Applied ML · **Period:** July–October 2026 · **Status:** Final

## 1. Goal

We fine-tuned four open-weight base models on our internal support-ticket dataset (12 intent classes) and compared three adaptation methods: full fine-tuning (Full-FT), LoRA and QLoRA. Every configuration was trained with three random seeds (13, 42 and 2026), for 36 runs in total. The full run log is in `llm_finetuning_experiments.csv`.

## 2. Setup

- **Base models:** Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, Phi-3-mini (3.8B)
- **Methods:** Full-FT (bf16), LoRA (rank 16, alpha 32), QLoRA (4-bit NF4, rank 16)
- **Hardware:** single 80 GB GPU per run, billed at $2.40 per GPU-hour
- **Metrics:** eval accuracy, macro F1, hallucination rate (share of answers citing a non-existent ticket field), inference latency per token, GPU-hours, peak VRAM, training cost

## 3. Results

Qwen2.5-7B was the strongest base model overall, with the highest mean eval accuracy across all methods and seeds. Llama-3.1-8B ranked second in mean accuracy, ahead of Mistral-7B, which makes it our recommended fallback model.

Full fine-tuning gave the best accuracy for every base model, but it is also the most memory-hungry method, peaking at roughly 65 GB of VRAM on average. QLoRA was the cheapest method to train, with a lower average training cost per run than LoRA, while LoRA kept accuracy closer to Full-FT.

Phi-3-mini is attractive for latency-sensitive deployment: it has the lowest inference latency, about 11 ms per token. It also had the lowest hallucination rate of the four models, making it the safest choice for customer-facing use.

## 4. Cost

The full experiment grid (36 runs) cost about $1,031 in GPU time.

## 5. Recommendation

Deploy Qwen2.5-7B with LoRA as the default model. Keep Phi-3-mini with QLoRA as a low-latency option for the chat widget.
