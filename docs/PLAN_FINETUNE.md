# Fine-tuning track: LFM3-1.7B, LoRA, model soup, speculative decoding

*Added 2026-11-25 with Ismail. Goals unchanged: a smaller model and a better Arabic tokenizer built
around roots and patterns. This track asks how far a small pretrained model goes with cheap
fine-tuning, and where our root/pattern work adds to it. Tasks 27-30.*

## Why a new base
Our own models are tiny (~2M parameters, trained from scratch on 5-10M words). LoRA, soups and speculative
decoding are tools for adapting and speeding up a *pretrained* model. The candidate is **LFM3-1.7B**
(Liquid AI): 128,000-token vocabulary, Arabic among its 16 languages, with a separate `LFM3-1.7B-Base`
checkpoint for fine-tuning (Hugging Face model cards). Its Arabic tokenization has not been measured
publicly, so step 1 measures it against ours on the same text.

## Each step gets one number against the baseline
| Step | Task | What | The number compared with the baseline |
|---|---|---|---|
| 0 | 27 | Tokenizer comparison: LFM3 vs our BPE-8k v3, root+pattern v3, AraGPT2, GPT-2, on the same text | tokens per word, characters per token, root integrity, round trip (and later, accuracy of a model using each) |
| 1 | 27 | **Baseline eval** of `LFM3-1.7B-Base` (no fine-tuning) on a fixed Arabic test set | bits per character on the test text; minimal pairs v2; structure pairs; textbook grammar questions (when the textbooks exist) |
| 2 | 28 | **LoRA** (Thinking Machines recipe): adapters on all linear layers incl. MLP, rank 32, LR ≈ 10× the full fine-tuning LR, effective batch ≤ 16 | the same eval, Δ vs step 1 |
| 3 | 29 | **Greedy model soup** of 3-5 LoRA runs (different LR and seed) | the same eval, Δ vs step 2's best single run and vs step 1 |
| 4 | 30 | **Speculative decoding:** (a) a tiny draft model with LFM3's tokenizer, (b) our root/pattern rules as a free draft for predictable affixes and word endings | speedup in tokens/sec and the acceptance rate, with output **identical** to plain decoding (greedy) |

## The fixed test set
- **Final test set: the school textbooks** (Ismail's ~14 digitized grammar books): their running text for
  bits per character, and their إعراب / grammar exercises as multiple-choice questions where they can be
  extracted. **Blocked until the books are in `projects/arabic-lm/data/textbooks/`.** Frozen once built
  (hash recorded); used only for the numbers in this table, never for training or tuning.
- **Until then (dev, for building):** the existing dev splits (dev_wiki v2, PADT dev, Fadel val), minimal
  pairs v2 and structure pairs. Every reported comparison says which set it used.

## Fair comparisons (Ismail's rule)
- Tokenizers: the same text (dev_wiki v2 sample + the textbook text), the same word splitting (the v2
  loader), the same metric code for all.
- Model quality: bits per **character**, never per token, so different tokenizers are comparable.
- LoRA vs baseline vs soup: the same eval script, the same test set, the same decoding settings.
- Soup members are chosen on **dev**; the textbook test set is scored once at the end of each step.

## Where jobs run
| Job | Needs | Where |
|---|---|---|
| Tokenizer comparison | CPU, < 2 GB | EZMO |
| LFM3 baseline eval (forward passes only) | ~3.5 GB in bf16 + activations | EZMO if a measured probe stays < 3.5 GB; otherwise the GPU machine |
| LoRA training, soup, speculative-decoding timing | a GPU (1.7B parameters) | **Kaggle (free T4/P100, needs `~/.kaggle/kaggle.json`) or a GPU VM.** The Azure for Students subscription has no GPU quota (checked 2026-11-07); an Azure CPU VM can't train this. Ismail to choose. |

## Technical notes
- **Averaging LoRA runs:** average the merged weight changes (each run's B·A, scaled), not the A and B
  matrices separately (averaging A and B gives a different product). All runs share the same base.
- **Greedy soup** (Wortsman et al., ICML 2022): sort runs by dev score; start with the best; add the next
  run only if the averaged model's dev score improves.
- **Speculative decoding** is lossless only when verification uses the main model's own probabilities
  (greedy: accept a drafted token only if it equals the main model's argmax). Test identity on 200 prompts.
- **Root/pattern draft:** after the main model has produced part of a word, the rules propose the rest when
  it's predictable: a clitic chain (و + ال …), a case ending fixed by a preceding حرف جر, or the remaining
  tokens of a word whose root and pattern the word analyzer (Task 22) already determines. Count how often
  that's possible and how often the main model accepts it.

## Sources
- LFM3-1.7B and LFM3-1.7B-Base model cards: huggingface.co/LiquidAI/LFM3-1.7B, huggingface.co/LiquidAI/LFM3-1.7B-Base
- "LoRA Without Regret", Thinking Machines (2025): thinkingmachines.ai/blog/lora/ ; TRL guide: huggingface.co/docs/trl/main/en/lora_without_regret
- Wortsman et al., "Model soups", ICML 2022
- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding", ICML 2023
