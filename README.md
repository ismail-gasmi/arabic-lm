# Roots, Not Pieces: Arabic language modeling built on root + pattern structure

**Mohamed Ismail Gasmi** · COMP 560 (Artificial Intelligence)

## Abstract
Most language models cut Arabic words into frequent character chunks (BPE), which splits the
consonantal root that carries a word's meaning. We built a tokenizer that splits each word into its
**root, pattern (وزن) and attached clitics** using the CAMeL Tools morphological analyzer, and compared
it with BPE in small decoder language models (~2M parameters) trained from scratch on 5-10M words of
Arabic Wikipedia, with three random seeds per setting and equal training data for every model. With
clean data, root + pattern beats BPE on every measure: dev bits per character (2.018 vs 2.106), bits on
unseen words (25.96 vs 29.93), root × pattern minimal pairs (87.2% vs 83.2%) and grammar minimal pairs
(92.0% vs 88.0%); the lead holds at 10M words but narrows slightly. We also measured how far explicit
Arabic grammar rules go on their own: prepositions and the definite-article rule decide the genitive case
of about 42% of words at 97% accuracy on held-out treebank text, but on harder tasks (full diacritization,
grammatical roles) small **trained** models clearly beat our hand-written rules.

## The idea
An Arabic word = **root** (usually 3 consonants: ك ت ب "writing") × **pattern** (a template: فاعِل "the
one who does it" → كاتِب "writer"; مَفْعَل "place" → مَكْتَب "office") + **clitics** (و "and", ال "the",
ـه "his"). BPE keeps a word's root letters in one token in only ~18% of words; our tokenizer does in ~99%.

| | BPE-8k | Root + pattern (ours) |
|---|---|---|
| Units | frequent byte pairs | `[PRO:ال] [R:ك.ت.ب] [P:مَفْعَلة]`, plus a small BPE fallback for names/loanwords (8.8% of words) |
| Vocabulary | 8,192 | 9,231 (3,800 roots, 2,881 patterns, clitics, 500 frequent particles, 2,000 fallback) |
| Tokens per word | 2.01 | 2.35 |

Models: a small decoder (4 layers, width 128), read either token by token (**flat**) or word by word
(**pooled**: each word's tokens summed into one vector, with a small decoder that spells the next word).

## Key results (all from `results/`; mean ± sd over 3 seeds unless noted)
| Experiment | BPE-8k | Root + pattern | Table |
|---|---|---|---|
| Dev bits/char, 5M words, flat (first run) | 2.193 ± 0.010 | 2.188 ± 0.003 | 01 |
| Dev bits/char, 5M words, **pooled** (one position per word) | 2.268 ± 0.002 | 2.189 ± 0.005 | 01 |
| Dev bits/char, 5M words, after data fixes | 2.106 ± 0.003 | **2.018 ± 0.003** | 02 |
| Unseen words (bits/word), after data fixes | 29.93 ± 0.06 | **25.96 ± 0.06** | 02 |
| Root × pattern minimal pairs (%) | 83.15 ± 0.48 | **87.22 ± 0.67** | 02 |
| Grammar minimal pairs (%) | 88.02 ± 0.36 | **92.00 ± 0.55** | 02 |
| Dev bits/char at 10M words | 2.003 ± 0.005 | **1.926 ± 0.004** | 03 |

Other findings:
- **Grammar rules alone** (table 05): prepositions + the ال rule decide the genitive of 41.6% of case-bearing
  words at 96.6% accuracy on held-out treebank sentences from plain text (99.2% with gold word analysis).
  Extending the rules to all three cases raises coverage to 66.6% but accuracy drops to 88.4% (nominative
  47.7%, accusative 61.5%).
- **Diacritization** (table 06): a small trained character model gets 4.11 ± 0.07% DER on the Fadel et al.
  Tashkeela benchmark (validation split), versus 40.6% for CAMeL's analyzer. Overwriting its case endings
  with our grammar rules made it worse (5.6%).
- **Grammatical roles on plain text** (table 07, one seed): a trained tagger reaches 88.2% role accuracy versus
  44.8% for the rule reader; giving it the rules' decisions as hints did not help overall.
- **Feeding grammar into the language model** (table 02, last three rows) changed bits/char and unseen-word
  scores by less than the seed noise; only grammar minimal pairs improved slightly (+1.3 points).
- Reference: the published AraGPT2-base (135M parameters, ~8.5B tokens) gets 1.44-1.63 bits/char on the same
  dev text (table 09). It is ~65× larger; this is a reference point, not a fair comparison.

## Limitations
- Tiny models (~2M parameters), 5-10M training words, one corpus (Arabic Wikipedia), CPU only.
- The root + pattern tokenizer depends on an external analyzer (CAMeL Tools), and is ~1.8× slower at
  inference than flat BPE in our implementation.
- The first flat-vs-flat comparison was a tie; root + pattern's clear lead appears only after fixing the
  data pipeline (punctuation stuck to words, windows cutting across sentences), which also improved BPE.
- The gap to BPE narrows slightly from 5M to 10M words; larger scales are untested.
- Some later results (role tagger, word analyzer) use one seed.
- An independent code audit (`docs/AUDIT.md`) found and fixed several evaluation bugs mid-project (a biased
  unseen-word scorer, ignored random seeds, broken minimal pairs). Claims made before those fixes were
  withdrawn; every number here is from after them.

## How to reproduce
The training runs took ~100+ CPU-hours on a laptop (Intel i5-5300U, 8 GB RAM, no GPU) and need the corpora,
which are not in this repository (see `data/LICENSES.md` for sources and licenses).
1. Environment: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/camel_data -i light`.
2. Data: download Arabic Wikipedia (`amitness/wikipedia_ar` on Hugging Face) and Tashkeela, then
   `src/clean_corpus.py` → `src/splits.py` (document-level 90/5/5 split).
3. Tokenizers: `src/tok_bpe.py`, `src/census_full.py`, `src/tok_rp.py`.
4. Models: `src/run_a5_suite.py` (table 01), `src/run_b2_suite.py` + `src/eval_b2_suite.py` (tables 02-03).
   Each run: `src/lm/train.py --config src/lm/configs/<arm>.json --seed <s> --train-words <n>`.
5. **Tables and figures from the saved outputs** (no retraining; needs only Python + matplotlib):
   `python scripts/make_results.py` reads `results/raw/` and rewrites `results/*.md`, `*.csv`, `*.png`.

Note: many scripts still contain the experiment machine's absolute paths (`/home/<user>/ezmo/...`); adjust
them, or run from a checkout at that path.

## Repository layout
```
results/        final tables (.md/.csv) and figures; results/README.md lists them; results/raw/ = saved run outputs
src/            tokenizers, models (src/lm), grammar rules engine (src/structure), evaluations
rules/          the grammar rules as YAML, each with a source
tests/          unit tests (pytest)
data/           licenses, small gold test sets; corpora are not included
docs/           AUDIT.md (code audit), ROADMAP.md, PLAN.md (full plan and history)
slides/         presentation slides (PDF)
scripts/        make_results.py and run scripts
```
