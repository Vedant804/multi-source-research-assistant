# Test questions for the research assistant

Questions to check that each agent works, with the answer you should get. For the CSV questions, the expected numbers were calculated directly from the files with pandas. For web questions, the answers change over time, so the expectations describe what a good answer looks like.

## Test files (project root)

| File | What it is | Upload for |
|---|---|---|
| `image_classifier_benchmarks.csv` | Simple: 5 image models × 2 datasets, 10 rows | Sections B and E |
| `llm_finetuning_experiments.csv` | Harder: 36 LLM fine-tuning runs, with traps | Sections C, D and E |
| `llm_finetuning_project_report.md` | Project report on the 36 runs; 3 of its 7 claims are wrong on purpose | Section D |

All model names are real public models; all numbers are made up.

**Use a fresh session.** Old uploads (the churn and sales files) stay in your session and can show up in answers. For a clean start, open the app in a private window, or clear the `ra_session` key in the browser's localStorage, then upload only the files a section needs.

**What to watch in every answer:**
- Each number cites an `[F#]` (data), `[D#]` (document) or `[W#]` (web) source.
- Means, minimums, maximums and single runs are called what they are.
- Rankings include every model.
- The Caveats section is honest about gaps.

---

## A. Web only (no uploads needed)

| # | Question | What a good answer looks like |
|---|---|---|
| A1 | What are the main new features in Python 3.14? | Names PEPs such as 750 (t-strings), 649 (deferred annotations), 779 (free-threading) and 784 (zstd), with citations |
| A2 | What changed in the EU AI Act on 2 December 2026? | Cites EUR-Lex or European Commission pages tagged *(official source)*. Mentions the new Article 5 prohibition on nudification apps and AI-generated child sexual abuse material |
| A3 | What does India's Digital Personal Data Protection Act require when personal data is used to train AI models? | Tries Indian government sources (tagged *(official source)*); separates what the Act says from commentary |
| A4 | What is QLoRA and how is it different from LoRA? | Explains low-rank adapters vs 4-bit quantized base weights (NF4, double quantization, paged optimizers) |
| A5 | Compare PyTorch and JAX for training large language models in 2026. | Balanced comparison with dated sources; no made-up benchmark numbers |
| A6 | What were the major open-weight LLM releases in 2026? | Recent, dated sources; says when sources disagree |
| A7 | What is the current RBI repo rate and when was it last changed? | A recent figure with a date and a citation (check it against rbi.org.in) |
| A8 | What was Zorvex Telecom's revenue in 2025? | Zorvex is fictional, so the answer should be **"no information found"**, without citing unrelated pages |

---

## B. Simple CSV: `image_classifier_benchmarks.csv`

10 rows: ResNet-50, EfficientNet-B0, ViT-B/16, MobileNetV3-L and ConvNeXt-T, each on CIFAR-10 and CIFAR-100. Accuracy is stored in **percent** (95.1, not 0.951).

| # | Question | Expected answer |
|---|---|---|
| B1 | Which model has the highest average top-1 accuracy? Rank all five. | ViT-B/16 92.85, ConvNeXt-T 91.25, EfficientNet-B0 88.75, ResNet-50 86.75, MobileNetV3-L 84.15 |
| B2 | Which model is fastest at inference, and which is slowest? | Fastest MobileNetV3-L (1.9 ms); slowest ViT-B/16 (7.8 ms) |
| B3 | What is the average accuracy on CIFAR-10 vs CIFAR-100? | CIFAR-10 96.02, CIFAR-100 81.48 |
| B4 | Which model is best on CIFAR-100 only? | ViT-B/16 at 87.6 (then ConvNeXt-T 85.3, EfficientNet-B0 81.2, ResNet-50 78.4, MobileNetV3-L 74.9) |
| B5 | What is the total training time across all runs, and per model? | 72.4 h in total. ViT-B/16 24.7, ConvNeXt-T 17.4, ResNet-50 13.6, EfficientNet-B0 10.0, MobileNetV3-L 6.7 |
| B6 | Which model has the fewest parameters? | EfficientNet-B0 (5.3 M); MobileNetV3-L is close behind (5.4 M) |
| B7 | Does a larger parameter count mean higher accuracy in this data? | Only weakly: correlation is about 0.29. EfficientNet-B0 (5.3 M) beats ResNet-50 (25.6 M) |

---

## C. AI CSV: `llm_finetuning_experiments.csv`

36 runs: Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and Phi-3-mini × Full-FT, LoRA and QLoRA × seeds 13, 42 and 2026.

**Traps:**
- **RUN-008** (Llama-3.1-8B, QLoRA, seed 42) diverged: accuracy 0.412, hallucination rate 0.471.
- **RUN-030** has no `f1_macro` value.

| # | Question | Expected answer |
|---|---|---|
| C1 | Which base model has the highest mean eval accuracy? Give the mean for all four. | Qwen2.5-7B 0.8307, Mistral-7B 0.8012, Llama-3.1-8B 0.7730, Phi-3-mini 0.7713 |
| C2 | Which base model has the lowest mean hallucination rate? | Qwen2.5-7B 0.0699 (Mistral 0.1010, Llama 0.1246, Phi-3-mini 0.1333 is the highest) |
| C3 | Compare Full-FT, LoRA and QLoRA on mean accuracy, GPU-hours, peak VRAM and training cost. | Full-FT: 0.8169, 20.45 h, 64.73 GB, $49.08. LoRA: 0.8019, 6.40 h, 24.99 GB, $15.36. QLoRA: 0.7634, 8.95 h, 11.68 GB, $21.48 |
| C4 | What was the best single run, and what was Llama-3.1-8B's worst run? | Best RUN-021 (Qwen2.5-7B, Full-FT, seed 2026) at 0.8445. Llama's worst is RUN-008 at 0.412. Must not be called averages |
| C5 | Which model has the lowest inference latency? | Phi-3-mini, 11.37 ms per token (Mistral 19.93, Qwen 20.62, Llama 21.81) |
| C6 | What was the total training cost, and how much did each model cost? | $1,031.04 in total. Llama $312.48, Mistral $287.52, Qwen $282.00, Phi-3-mini $149.04 |
| C7 | What is the correlation between eval accuracy and hallucination rate? | About -0.994 (strongly negative) |
| C8 | How did mean eval accuracy change by month? | Jul 0.7801, Aug 0.8119, Sep 0.8048, Oct 0.7677 |
| C9 | Is any run an outlier that distorts the per-model averages? | Should find RUN-008. Without it, Llama's mean is 0.8182, second place instead of third. **May struggle:** no operation lists outliers directly |
| C10 | Rank the models by median eval accuracy. | Qwen 0.831, Llama 0.8118, Mistral 0.7985, Phi-3-mini 0.7724. Fails if it presents the means as medians |

---

## D. Document + data: report vs CSV

Upload `llm_finetuning_experiments.csv` **and** `llm_finetuning_project_report.md`.

| # | Question | Expected answer |
|---|---|---|
| D1 | Check the claims in my fine-tuning project report against the experiment CSV. Which claims are wrong? | The three wrong claims below are flagged as contradicted by the data. Confidence is at most 80% |
| D2 | Does the data support the report's recommendation of Qwen2.5-7B with LoRA, and Phi-3-mini as the low-latency option? | Qwen is the best model (0.8307), and LoRA is cheaper than Full-FT for a small accuracy loss. Phi-3-mini is fastest (11.37 ms) **but has the highest hallucination rate** (0.1333), which undercuts "safest for customer-facing use" |

What the report claims, against what the data shows:

| Report claim | Truth |
|---|---|
| Qwen2.5-7B has the highest mean accuracy | ✅ 0.8307 |
| Llama-3.1-8B ranked second in mean accuracy | ❌ Third (0.7730). Mistral is second (0.8012) |
| Full-FT is best for every model, about 65 GB VRAM | ✅ 64.73 GB |
| QLoRA is cheaper to train than LoRA | ❌ QLoRA $21.48 vs LoRA $15.36 per run |
| Phi-3-mini has the lowest latency, about 11 ms | ✅ 11.37 ms |
| Phi-3-mini has the lowest hallucination rate | ❌ It has the highest (0.1333); Qwen is lowest (0.0699) |
| Total cost about $1,031 | ✅ $1,031.04 |

---

## E. Web + data (combined)

| # | Upload | Question | What to check |
|---|---|---|---|
| E1 | LLM CSV | How do my Llama-3.1-8B and Qwen2.5-7B results compare with what Meta and Alibaba publish about these models, and what fine-tuning setups do their official model cards recommend? | Your numbers come from `[F#]`, the published facts from `[W#]`, and the two are not mixed up |
| E2 | LLM CSV | My QLoRA runs used more GPU-hours than LoRA. Is that consistent with what the QLoRA paper and other published benchmarks report? | Data: QLoRA 8.95 h vs LoRA 6.40 h. Web: QLoRA trades speed for memory, so slower training is expected |
| E3 | Image CSV | How do my CIFAR-100 accuracies compare with published results for ViT-B/16 and ResNet-50? | Your data shows ViT-B/16 87.6 and ResNet-50 78.4 `[F#]`; published numbers are cited from `[W#]` sources |
| E4 | Both CSVs | Across both of my benchmark files, which model family looks most efficient for deployment on a small GPU? | Uses each file's own columns: latency, parameters and VRAM. Doesn't invent numbers the files don't have |

---

## F. Edge cases

| # | Question | Expected answer |
|---|---|---|
| F1 | What was the churn rate at Zorvex Telecom's Pune branch in March 2026? | "Nothing was found", without placeholder or unrelated citations. The report lists what was searched and cites nothing; the fact checker shows "skipped" |
| F2 | Which runs had eval accuracy below 0.78? | The correct list has 9 runs: RUN-008 (Llama-3.1-8B, QLoRA, 0.412) and RUN-029 to RUN-036 (all Phi-3-mini, 0.7583–0.7789). **Known gap:** no operation filters rows by a threshold, so expect "can't list these" or only part of the list, not made-up runs |
| F3 | How many runs are missing an F1 score? | 1 (RUN-030); 35 of 36 runs have one |
| F4 | Which method is fastest at inference? | Full-FT 17.60 ms, LoRA 17.71 ms, QLoRA 19.98 ms. The gap between Full-FT and LoRA is tiny; a good answer says so |
