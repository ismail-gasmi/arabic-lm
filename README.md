# Roots, Not Pieces: Arabic Language Modeling Built on Root + Pattern Structure

**Mohamed Ismail Gasmi** · COMP 560: Artificial Intelligence · Final project
**Paper:** [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/`](paper/)) · **Slides:** [`slides/How_Arabic_Builds_Meaning.pdf`](slides/How_Arabic_Builds_Meaning.pdf) · **All tables and figures:** [`results/`](results/README.md)

## Abstract
Standard language-model tokenizers (BPE) cut Arabic words into frequent character chunks, which usually
breaks apart the consonantal **root** that carries a word's meaning. This project asks whether a small
Arabic language model does better when it reads words the way Arabic grammar describes them: as a
**root** (ك ت ب, "writing") poured into a **pattern** (وزن: فاعِل "the one who does it" → كاتِب "writer"),
plus attached **clitics** (و "and", ال "the"). We built a root + pattern tokenizer on top of the CAMeL Tools
morphological analyzer and compared it with BPE in small decoder language models (~2M parameters) trained
from scratch on 5-10M words of Arabic Wikipedia, with three random seeds per setting and identical training
data for every model. **With clean data, root + pattern beats BPE on every measure we used**: 4% lower dev
bits per character (2.018 vs 2.106), 13% fewer bits on words never seen in training (25.96 vs 29.93), and
about 4 points higher on morphology and grammar minimal pairs. The advantage holds at 10M words, though it
narrows slightly. We also tested how far explicit grammar rules go without learning: prepositions and the
definite-article rule decide the genitive case of ~42% of words at 97% accuracy, but for full diacritization
and for finding subjects and objects, small trained models clearly beat our hand-written rules.

## Results at a glance
All numbers are means ± standard deviation over seeds 101, 102, 103 unless noted; every number is
regenerated from saved run outputs by `scripts/make_results.py` (see [`results/`](results/README.md)).

| Measure (lower ↓ / higher ↑ is better) | BPE-8k | Root + pattern | Source |
|---|---|---|---|
| Dev bits per character ↓ (5M words) | 2.106 ± 0.003 | **2.018 ± 0.003** | table 02 |
| Unseen words, bits per word ↓ | 29.93 ± 0.06 | **25.96 ± 0.06** | table 02 |
| Root × pattern minimal pairs ↑ | 83.15 ± 0.48% | **87.22 ± 0.67%** | table 02 |
| Grammar minimal pairs ↑ | 88.02 ± 0.36% | **92.00 ± 0.55%** | table 02 |
| Dev bits per character ↓ (10M words) | 2.003 ± 0.005 | **1.926 ± 0.004** | table 03 |
| Dev bits per character ↓, one position per word ("pooled") | 2.268 ± 0.002 | **2.189 ± 0.005** | table 01 |

<p align="center">
<img src="results/fig1_main_2x2_dev_bpc.png" width="48%" alt="Dev bits per character for the four models">
<img src="results/fig2_scaling_dev_bpc.png" width="44%" alt="Dev bits per character at 5M and 10M words">
</p>

## Main findings
1. **Root + pattern tokens help a small model, and the effect is robust.** On clean data it wins on every
   metric, on every seed, by many times the seed-to-seed spread (table 02). The largest gain is on words the
   model never saw in training (−13% bits), where knowing the root and pattern matters most.
2. **Only root + pattern survives reading one word at a time.** Pooling each word's tokens into one position
   costs BPE 0.075 bits/char; it costs root + pattern nothing (table 01).
3. **More data narrows the gap, but doesn't close it.** From 5M to 10M words the bits/char gap shrinks from
   0.088 to 0.077 and the grammar-pair gap from 4.0 to 2.7 points (table 03).
4. **Grammar rules are precise but narrow.** Rules for prepositions (حروف الجر), construct phrases (إضافة) and
   adjectives (نعت) decide the genitive of ~42% of case-bearing words at 96.6% accuracy from plain text on
   held-out treebank sentences. Extending them to nominative and accusative cases drops accuracy to 48% and
   62% for those cases (table 05).
5. **Where it's hard, trained models beat rules.** A small trained character model restores diacritics with
   4.11% error vs 40.6% for the CAMeL analyzer, and overwriting its case endings with our rules made it
   *worse* (table 06). A trained tagger finds grammatical roles at 88% vs 45% for the rule-based reader
   (table 07, one seed).
6. **Feeding grammar into the language model barely helped.** Grammar state as input, or grammar labels as an
   extra training target, changed bits/char and unseen-word scores by less than the seed noise; only grammar
   minimal pairs rose slightly (+1.3 points; table 02).

## Method
**Data.** Arabic Wikipedia (CC BY-SA) and the Tashkeela vowelled corpus (GPLv2), split by *document* 90/5/5
into train / dev / test, with duplicate lines removed across splits. Models train on the first 5M or 10M
words of the Wikipedia training split; every model in a comparison sees exactly the same words. Held-out
evaluation sets: the UD Arabic-PADT treebank (CC BY-NC-SA 3.0) and the Fadel et al. (2019) Tashkeela
diacritization benchmark. Sources and licenses: [`data/LICENSES.md`](data/LICENSES.md).

**Tokenizers** ([table 04](results/04_tokenizers.md)).
| | BPE-8k (baseline) | Root + pattern (ours) |
|---|---|---|
| How a word is split | frequent byte pairs | `[PRO:ال] [R:ك.ت.ب] [P:مَفْعَلة]`, from CAMeL Tools' in-context analysis |
| Vocabulary | 8,192 | 9,231: 3,800 roots, 2,881 patterns, clitics, 500 frequent particles, 2,000 fallback BPE pieces |
| Tokens per word | 2.01 | 2.35 |
| Root letters kept in one token | ~18% of words | ~99% |
| Words it can't analyze | – | 8.8% (names, loanwords → fallback BPE) |

**Models.** A decoder-only transformer (4 layers, width 128, 4 heads, RoPE, SwiGLU, tied embeddings),
~1.9-2.2M parameters, trained for one epoch with AdamW (lr 1e-3, cosine schedule) on a laptop CPU. Two ways
of reading: **flat** (one position per token) and **pooled** (one position per word; the word's tokens are
summed, and a one-layer local decoder spells the next word).

**Metrics.**
- *Dev bits per character*: total negative log-likelihood of the dev text (bits) ÷ its number of characters.
  Per character, so models with different tokenizers are compared fairly.
- *Unseen words*: bits per word, in context, on dev words that never occur in the training text (for tables
  02-03, only those whose root and pattern are known: 2,684 occurrences). The same occurrences are scored for
  every model.
- *Root × pattern minimal pairs*: 746 dev sentences, two comparisons each (1,492); the model must prefer the real word over the same root
  in a wrong pattern, or the same pattern with a wrong root.
- *Grammar minimal pairs*: 1,800 treebank sentences with one rule broken (definite-article agreement, gender
  agreement, a verb after a preposition).
- A difference counts only if it exceeds twice the larger seed standard deviation **and** has the same sign
  on every seed (pre-registered before each run).

## What didn't work
- **Meaning in single letters** (e.g., whether خ carries "softness"): a weak signal in one corpus and one
  method, not robust enough to claim.
- **Root "trees"** (shared first two letters → shared meaning) and **building a root's meaning from its
  letters**: no signal, and worse models, respectively.
- **Grammar rules overriding trained models** (diacritics) and **grammar as extra model input**: no gain or
  harm (findings 5-6).
- **Rule-based question answering** over stored sentence structures lost to simple word overlap (89.7% vs
  96.9% retrieval) on our synthetic test.

## Limitations
- Tiny models (~2M parameters), 5-10M training words, one corpus, CPU only. Behaviour at larger scale is untested.
- The root + pattern tokenizer depends on an external analyzer (CAMeL Tools): every word must be analyzed in
  context before the model sees it, an extra preprocessing cost BPE doesn't have.
- In the first experiment (table 01) flat root + pattern and flat BPE tied on bits/char; the clear lead appeared
  only after fixing the data pipeline (punctuation attached to words, windows cutting across sentences), and
  those fixes improved BPE too.
- The role tagger and word analyzer results use one seed. The diacritization numbers are on the benchmark's
  validation split; the test split has not been used.
- Several evaluation bugs were found by a mid-project code audit ([`docs/AUDIT.md`](docs/AUDIT.md)): a biased
  unseen-word scorer, ignored random seeds, broken minimal pairs. Every claim made before those fixes was
  re-run or withdrawn; all numbers here come from after them.

## How to reproduce
**Tables and figures from the saved outputs** (Python 3 + matplotlib; no training):
```bash
python scripts/make_results.py
```
This reads [`results/raw/`](results/raw) and rewrites every `results/*.md`, `*.csv` and `*.png`.

**Full training runs** (~100+ CPU-hours in total; corpora are not included in this repository):
1. Environment: `python -m venv .venv`, then `.venv/bin/pip install -r requirements.txt` and `.venv/bin/camel_data -i light`.
2. Data: download Arabic Wikipedia (`amitness/wikipedia_ar` on Hugging Face) and Tashkeela; run
   `src/clean_corpus.py`, then `src/splits.py`.
3. Tokenizers: `src/tok_bpe.py`, `src/census_full.py`, `src/tok_rp.py`.
4. Models: `src/run_a5_suite.py` (table 01); `src/run_b2_suite.py` and `src/eval_b2_suite.py` (tables 02-03).
   A single run: `src/lm/train.py --config src/lm/configs/<model>.json --seed <seed> --train-words <n>`.
5. Tests: `pytest tests -q`.

Many scripts still contain the experiment machine's absolute paths (`/home/<user>/ezmo/...`); adjust them, or
run from a checkout at that path.

## Repository layout
```
README.md        this file
paper/           the 4-page report: main.tex, references.bib, the figure, the style file, and the compiled main.pdf
results/         final tables (.md, .csv) and figures; results/raw/ holds the saved run outputs they come from
slides/          the presentation (PDF)
src/             all code; src/README.md says which file produces which table
rules/           the grammar rules as YAML files, each with a cited source
tests/           unit tests (pytest)
data/            licenses and small gold test sets (corpora not included)
docs/            AUDIT.md: the mid-project code audit and its fixes
scripts/         make_results.py and run scripts
```

## Credits
**Mohamed Ismail Gasmi**: research idea, the grammar procedure, rule and data review, and the presentation.

AI assistants contributed as co-authors of the engineering:
- **Claude Code** (Anthropic): experiment planning, code review, and the mid-project audit
  ([`docs/AUDIT.md`](docs/AUDIT.md)).
- **Nova**, a Gemini-based coding agent (Google): ran the experiments and wrote the first versions of most
  of the code in `src/`.

**Code, data and models by others** (details and licenses in [`data/LICENSES.md`](data/LICENSES.md)):
- [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools) (Obeid et al., 2020): morphological analysis behind the root + pattern tokenizer.
- [PyTorch](https://pytorch.org) and Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers) (BPE training).
- Arabic Wikipedia via [`amitness/wikipedia_ar`](https://huggingface.co/datasets/amitness/wikipedia_ar) (CC BY-SA); the Tashkeela corpus (GPLv2); the Fadel et al. (2019) diacritization benchmark; UD Arabic-PADT (CC BY-NC-SA 3.0); Quranic Arabic Corpus roots.
- AraGPT2-base (Antoun et al., 2021), used only as a reference point in table 09.

Every number in this README was checked against the saved result files. All experiments ran on an old
laptop (Intel i5-5300U, 8 GB RAM, no GPU).

## References
- Obeid et al. (2020). CAMeL Tools: An open source Python toolkit for Arabic NLP. LREC.
- Fadel et al. (2019). Arabic text diacritization using deep neural networks. arXiv:1905.01965.
- Universal Dependencies, UD_Arabic-PADT treebank (Prague Arabic Dependency Treebank).
- Zerrouki & Balla (2017). Tashkeela: Novel corpus of Arabic vocalized texts. Data in Brief.
- Antoun et al. (2021). AraGPT2: Pre-trained transformer for Arabic language generation. WANLP.
- Asgari et al. (2025). MorphBPE: A morpho-aware tokenizer. arXiv:2502.00894.
- Sennrich et al. (2016). Neural machine translation of rare words with subword units (BPE). ACL.
