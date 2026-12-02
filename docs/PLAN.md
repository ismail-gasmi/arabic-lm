# Arabic LM: read Arabic through its own structure

*Project plan v3, Nov 13, 2026 · Ismail Gasmi · planner: Claude Code (arabic)*
*v2 (Nov 7, root × pattern tokenizer and tiny models) is in git history (`git show 45bf7ea:projects/arabic-lm/PLAN.md`).
v3 follows the audit (`AUDIT.md`) and a design discussion with Ismail on Nov 13.*

## 0. Goal and claim

**Goal.** A system that **reads** Arabic the way the grammar describes it:
- words as root × pattern + clitics;
- sentences as segments (مركبات) that grammatical tools (أدوات) and the ال rule tie together.

Rules decide everything they can at almost no compute. A small model decides only what the rules
leave open. Writing (generation) comes later, on the same structure.

**Principle (Ismail):** make the structure right before making the model bigger.
"Right" is measured: what share of decisions the rules make, and how often they're correct.

**The claim we're working toward:**
> "Arabic's grammatical tools, the ال rule and agreement decide **41.6% to 52.8%** of case-bearing words
> with **91.9% to 99.2%** accuracy at near-zero compute (>4,500 words/s on CPU, 0 neural params).
> Giving that structure to a small root × pattern model improves **Z** at the same size and the same
> training words: 3 real seeds, a fair scorer, a noise floor from real seeds, and an external benchmark."

*X and Y measured in Task 09 S7 (UD Arabic-PADT & Tashkeela test splits; `reports/2026-11-13_09-S7.md`). Z is tested in Task 10.*

## 1. Where we are (verified by the planner against result files, Nov 13)

### 1a. Status of every idea tried so far
| Idea | Task | Honest status | Evidence (file) |
|---|---|---|---|
| Root × pattern (RP) tokenizer | 02-03 | **Works as engineering**: 9,072 tokens, round trip 100%, root integrity ~99% (per report 03-T2). **Helps unseen words** in a flat model by ~0.9 bits/word, consistent over 3 seeds (A5, in progress) | `results/a5/*.jsonl` |
| Word pooling (one position per word) | 03-08 | **Costs quality and time so far**: bpe8k_pooled dev bits/char 2.268 vs flat 2.193 (3 seeds), and ~3× slower per word. rp_pooled 3-seed runs still running | `results/a5/` |
| Old "14% unseen-word win", "0.44M beats 4M" | 03-04 | **Retracted**: the scorer was biased; with fair scoring the overall flat-vs-pooled gap is −0.3% | `results/unseen_types_summary_smoke5m_fair.json` |
| Minimal pairs (root × pattern) | 03, 08-A3 | **Real, one seed**: v2 set (fixed distractors), rp_pooled 86.8% vs bpe8k_flat 81.35% (avg of types a, b). 3-seed check pending | `results/rp_pairs_eval_smoke5m_v2.json` |
| Pattern as features / operator | 04-T6 | **Hurt when replacing the free pattern vector**: dev bits/char 2.667 (features) and 2.649 (operator) vs 2.491 (free), ~1.36M words each. Not yet tried *added on top* | `checkpoints/t6_arm_*/summary.json` |
| Letter meaning (خ, ش, غ) | 05-06 | **Suggestive**: خ survives a frequency-matched null; ش, غ exploratory only. One corpus, one method | `results/letter_robustness_tests.json` |
| Permutation families (H2) | 05, 07 | **Not supported** (no signal beyond the null) | `results/h2_h3_submorphemes.json` |
| Two-letter cores (H3) | 05, 07 | **Not supported** | same |
| Tree of meaning (C1 → C1C2) | 07-T1 | **Not supported**: 0/25 and 0/54 branches survive FDR 10% | `results/root_tree_eval.json` |
| Letter-built ("compositional") roots | 06 | **Failed**: dev bits/char +0.099 vs free roots | `checkpoints/comp5m/*/summary.json` |
| Sound-intensity weight | 07 | **Unverified**: the ranks weren't blind. Waiting for Ismail's blind ranking (Task 08 C) | `data/gold/intensity_blind_ismail.tsv` |
| Ternary / BitNet | 08-B2 | **Not started**. Deferred (§6) | none |

### 1b. What the numbers teach
1. **Grammatical, deterministic structure helps; meaning hidden inside letters mostly doesn't.**
   Roots and patterns help on unseen words and minimal pairs. Letter-level meaning, trees and cores
   are weak or null. So the next gains should come from *more grammar*, not more letter semantics.
2. **The RP gain shows up in a flat model.** Pooling isn't needed for it, and pooling is expensive.
   The pooled-vs-flat decision waits for the rp_pooled seeds in A5.
3. **Our unseen-word test is mostly names.** With the fair scorer on 200k dev words there are 444
   occurrences: 56 "root and pattern known", 388 fallback (names, loans). Morphology claims need a
   bigger, morphology-focused test (Task 09 S5 builds one).
4. **Rules beat features that replace learning.** Replacing the free pattern vector with features
   hurt. Structure should be *added* (extra inputs, an extra training target, soft priors), never
   swapped in for what the model learns.

## 2. The reading pipeline (agreed Nov 13)

Choices (Ismail, Nov 13):
- unvowelled input, with any written harakat used as hints;
- keep a short list of analyses and let context choose;
- rules are **soft** (the model can overrule them);
- reading first, writing later.

```
raw sentence
 0  normalize (tatweel, Unicode), keep written harakat as hints                    rules, ~0
 1  frequent-word cache: precomputed analyses for the top ~50k forms               table, O(1)
 2  peel clitics in fixed order (و/ف → ب/ل/ك → ال or س; enclitic pronouns)         small state machine
 3  stem → root × pattern; weak-root rules restore hidden radicals (قال → ق.و.ل)    rules + pattern tree
 4  short list of analyses (≤ 4), ranked; context picks later                      analyzer
 5  SEGMENTS (مركبات): grammatical tools open segments; the ال rule and agreement   rules (new, Task 09)
    link words inside them; each word gets a role and, where decided, a case
 6  word vector = root + pattern + clitics + pattern features + segment/role       embeddings
 7  small context model over words (or segments)                                   the only deep part
 8  scoring / prediction, with grammar as a soft prior                             model + rules
(9  writing: root × pattern + weak-root changes + clitics + case ending → surface   rules, later)
```

### 2a. Segments, starting with أدوات الجر
A حرف جر (في، من، إلى، عن، على، ب، ل، ك، …) opens a **مركب جري**:
- the noun after it is **majrūr**;
- that noun can extend into an **إضافي** chain and carry a **نعت**;
- each part of the chain is decided by the **ال rule**:

| Word 1 | Word 2 | Structure |
|---|---|---|
| no ال (and no tanwīn) | definite noun (ال or itself a construct) | **إضافي**: word 2 majrūr (كتابُ الطالبِ) |
| ال | adjective with ال, agreeing | **نعتي**: same case (الكتابُ الجديدُ) |
| no ال, tanwīn | adjective, no ال, agreeing | **نعتي, indefinite** (كتابٌ جميلٌ) |
| ال | adjective, no ال | **مبتدأ + خبر**: a full sentence (الكتابُ جديدٌ) |

The one open judgement, noun vs adjective for word 2, is mostly decided by the pattern (وزن).
The genuinely hard cases (two names in a row, as in ضرب موسى عيسى) go to the model, and we count them.

**How the structure is measured, before any model:**
- **coverage** = share of words whose role and case the rules decide;
- **accuracy** on those words;
- each run twice: with *gold* word features (tests the rules alone) and with *CAMeL* features (tests the whole pipeline).

Gold sources: UD Arabic-PADT (MSA news, gold dependencies and case) and the Fadel et al. Tashkeela
diacritization benchmark (case endings written in).

### 2c. The layers (hypothesis to test, Nov 13)
Arabic can be read in layers. Each layer has its own unit, its own rules and its own cost:

| Layer | Unit | Rules that live there | What it should decide |
|---|---|---|---|
| 1 word | one word | clitic order, root × pattern, weak-root changes, what each وزن means | word class, definiteness, gender, number, verb form, derived-noun type |
| 2 مركب | 2-3 words | أدوات الجر، الظروف، the ال rule, agreement | case inside the phrase; إضافي vs نعتي |
| 3 clause (جملة) | a verb or a مبتدأ with what belongs to it | فعل + فاعل + مفعول به; مبتدأ + خبر; إنّ / كان and sisters; agreement between verb and subject | roles, and the case that follows from them |
| 4 sentence | clauses | connectors (و، ف، ثم، أو، لكن، بل…) | how clauses relate |

The link between تشكيل and role runs both ways: a case ending narrows the role (marfūʿ → فاعل, مبتدأ
or خبر), and a role fixes the case ending. Task 10 E3 measures how much each tells about the other.

### 2d. Structure search (Task 10): find the right units by measuring, not by guessing
Earlier tasks tried ideas one model at a time, with setups that turned out to be wrong (biased
scorer, ignored seeds, broken test sets, and punctuation glued to words). Task 10 compares **ways of
cutting the text** before any model is trained:

- **Setups:** flat BPE tokens; flat words; fixed 2-word chunks; fixed 3-word chunks; مركبات (Task 09
  segments); clauses split at connectors; segments inside clauses.
- **Measured for each, on gold-annotated text (UD Arabic-PADT):**
  1. *links kept*: the share of grammatical links (جر، إضافة، نعت، فعل→فاعل، فعل→مفعول، مبتدأ→خبر،
     عطف، نواسخ) whose two words fall in the same unit;
  2. *decisions correct*: accuracy of case and role when a small classifier (or the rules alone)
     sees only that unit;
  3. *cost*: an attention-cost proxy, Σ(unit length²) + (number of units)².
- **Outcome:** a cost-vs-links table. Setups that no other setup beats on both go into the model
  (Task 11), each tested alone, 3 seeds, equal words.
- **Also in Task 10:** is a وزن a consistent transformation of the root's meaning (offset vector vs
  matrix, tested on held-out roots)? This is the proper version of the pattern-operator idea.

### 2b. Where compute is saved (all to be measured, not assumed)
- the cache: most word tokens never reach the analyzer;
- rules: decisions the model never has to learn;
- a smaller output: patterns (~700) then roots (~3.7k) instead of one big softmax;
- fewer positions *only if* pooling earns its cost.

Every model comparison reports FLOPs per word and real words/sec on EZMO.

## 3. Arabic structure we haven't used yet: comparison and picks

| Phenomenon | How much text it touches | Build it in as | Expected gain | Risk / cost | Evidence | Pick |
|---|---|---|---|---|---|---|
| **Grammatical tools (أدوات), starting with الجر; the ال rule; agreement → roles and case** | particles and pronouns are **38%** of tokens (`results/census_full_summary.json`); case endings are the hardest part of diacritization (case-ending error 3.6-9.9% in published systems) | rules → segment and role features; case as an auxiliary training target | accuracy; less for the model to learn; directly measurable | homographs (مِن/مَن, حتى); analyzer errors | Fadel et al. 2019; arXiv 2109.14150; Darwish et al. 2017 (see refs); grammar: al-Ghalayini, Ryding 2005 | **1** |
| **Weak roots (مثال، أجوف، ناقص)**: canonical root + canonical pattern + a weak-change tag | **74%** of distinct vowelled patterns occur with weak roots (`results/weak_pattern_share.json`); 2 of the top 2 roots are hollow (ق.و.ل، ك.و.ن) | tokenizer change (fewer, shared patterns) | smaller vocabulary; better sharing for unseen words | needs reliable إعلال rules; analyzer already marks weak radicals as `#` | own census; standard morphophonology (Ryding 2005, ch. on weak verbs) | **2** |
| **Pattern meaning: the ten verb forms (I-X), derived nouns (فاعل، مفعول، مكان، آلة، مصدر), broken plural ↔ singular** | most content words; broken plurals ≈ 10% of tokens and ≈ 41% of frequent plural types | pattern *feature* vectors **added** to the free pattern vector, plus an auxiliary "predict the pattern's category" target | unseen words with a known pattern; analogies | our 04-T6 attempt *replaced* the free vector and hurt (2.67 vs 2.49) | Goweder & De Roeck 2001; Boudelaa & Gaskell 2002; own 04-T6 | **3** |
| Clitics and affixes | ~every sentence | already in the RP tokenizer (16 proclitics, 32 enclitics) | done | none | 03-T2 | done |
| Diacritics as input | only partly vowelled text | hints that narrow the short list | ambiguity drops where marks exist | most MSA has none | own A1 work | inside step 0 |
| Case endings | every declinable word | *output* of the structure (evaluation and auxiliary target), not input | measurable | none extra | as row 1 | part of 1 |
| Agreement, idafa | most noun phrases | part of the segment rules | as row 1 | as row 1 | as row 1 | part of 1 |

**Order:** 1 (Task 09: rules alone; Task 10: into the model) → 2 (tokenizer v3) → 3 (added
features + auxiliary target). Each one is tested alone before combining (hub rule: keep ideas
separate until each one works).

## 4. Measurement standard (every model result, from now on)
- **3+ real seeds**; the seed is recorded in every log line and summary.
- **Equal training words** for every arm; never equal minutes.
- **Fair scorer:** `lm/unseen_scoring.py`, in context, same occurrences for every arm, skips counted.
- **Noise floor** from those seeds (mean, sd, range). An effect counts only if the mean difference
  is > 2 × the larger sd **and** has the same sign for every seed.
- **One external benchmark** per claim:
  - Structure: UD Arabic-PADT and the Fadel Tashkeela test (case endings), next to published numbers.
  - Language model: bits per character next to AraGPT2-base on the same text (Task 08 B3).
- RAM < 3.5 GB on EZMO; FLOPs per word and words/sec reported.
- Every number in a report cites the result file it came from.

## 5. Roadmap
| Task | What | Where | Status |
|---|---|---|---|
| 08 Part A | Audit fixes, fair re-score, minimal pairs v2, 3-seed re-run (A5) | EZMO | A0-A4 done; A5 running |
| 08 B1, B3 | Cost metrics; AraGPT2 reference on the same text | EZMO | after the A5 gate |
| **09** | **أدوات الجر + ال rule: rule inventory, segmenter, measured alone on UD-PADT and Tashkeela; a morphology-focused unseen-word test** | EZMO | **new** |
| **10** | **Structure search: locality map, decision layers, تشكيل ↔ role, connectors and clauses, cost model, وزن as transformation. No LM training** | EZMO | **new** |
| **11** | **Code-review fixes (evaluation, rules as data, segmenter logic), wider rules (indefinite إضافة، عطف، إنّ وأخواتها، النصب والجزم), then structure into a flat root + pattern model as a causal grammar state and as auxiliary targets: 5 arms × 3 seeds, v2 data** | EZMO | **new** |
| **12** | **Sentence reader: Ismail's 7-step procedure (clauses, openers, verb, sentence type, roles, murakkabat and case, frames), each step measured against gold** | EZMO | **new** |
| **13** | **Responder: word and sentence realizer (also a diacritizer), frame transformations, question answering from stored frames, the reader as judge of model output** | EZMO | **new** |
| later | Weak-root canonical tokenizer; pattern features added on top; GPU scale-up of root + pattern vs BPE (needs a Kaggle token) | - | parked |
| later | Other tools (إن وأخواتها، كان وأخواتها، النصب، الجزم، العطف، الشرط); nesting; writing; ternary (08 B2); GPU scale (08 B4) | – | deferred |
| any time | Sound intensity with Ismail's blind ranks (08 C) | EZMO | waiting for Ismail |

## 6. Machines
| Job | Where | Limit |
|---|---|---|
| Rules, analysis, measurement, tokenizers, ≤ 5M-word models | EZMO (i5-5300U, 7.6 GB, no GPU) | < 3.5 GB RAM, < 3 h per job, one heavy job at a time |
| Larger models | Kaggle free GPU (token needed) | ~25 GPU-h/week |
| Planning, review | Ismail's laptop | – |

## 7. Repo layout additions
```
rules/jar.yaml, rules/al_gate.yaml   tool and ال rules (Task 09), reviewed by Ismail
src/structure/                       segmenter, features, evaluation against UD and Tashkeela
data/external/                       UD_Arabic-PADT, Fadel benchmark (git-ignored, licenses in LICENSES.md)
```

## 8. Log
| Date | What happened |
|---|---|
| Oct 24 | v1: redundancy, dots, rules, RP tokenizer |
| Nov 7 | v2: root × pattern for small models. Dots dropped |
| Nov 7-10 | Tasks 02-07 (EZMO): tokenizers, tiny models, letter meaning, trees, intensity |
| Nov 12 | Independent audit (`AUDIT.md`): biased scorer, seed bug, broken minimal pairs, non-blind intensity labels |
| Nov 12-13 | Task 08 A0-A4 done on EZMO: 89/89 tests, corrections note, fair re-score, minimal pairs v2 |
| Nov 13 | v3: structure first. Reading pipeline agreed; أدوات الجر and the ال rule first (Task 09) |
| Nov 13 | Layers and structure search added (§2c-2d, Task 10). Found: the LM loader leaves punctuation glued to words (Task 10 E0) |
| Nov 13 | Task 08 done: root + pattern beats BPE on unseen words on 3 seeds (flat 30.76 vs 31.70 bits/word); pooling does not help. Task 09 done: rules decide ~42% of case-bearing words at 99% (gold features) / 97% (CAMeL) on PADT test. Planner code review → Task 11 |
| Nov 16 | Task 11 done (15 runs, checked by the planner from result files): root + pattern beats BPE on dev bits/char (2.018 vs 2.106), unseen words (25.96 vs 29.93 bits/word), root x pattern pairs (87.2% vs 83.2%) and structure pairs (92.0% vs 88.0%) on every seed. Grammar state + auxiliary labels add about 1.3 points on structure pairs and nothing measurable elsewhere |
| Nov 16 | Ismail's sentence procedure (split, opener, verb, type, slots, murakkabat, store) becomes Task 12 (reader). Task 13: writing and answering from stored frames |

## References
- Fadel, Tuffaha, Al-Jawarneh, Al-Ayyoub. *Arabic Text Diacritization Using Deep Neural Networks.* 2019. arXiv 1905.01965; benchmark: github.com/AliOsm/arabic-text-diacritization (MIT; text from Tashkeela, GPLv2)
- UD Arabic-PADT (Prague Arabic Dependency Treebank in Universal Dependencies): 7,664 sentences, 282,384 tokens, CC BY-NC-SA 3.0. https://universaldependencies.org/treebanks/ar_padt
- Diab, Hacioglu, Jurafsky. *Automatic Tagging of Arabic Text: From Raw Text to Base Phrase Chunks.* NAACL 2004. https://aclanthology.org/N04-4038/ ; Diab. *Improved Arabic Base Phrase Chunking with a New Enriched POS Tag Set.* 2007. https://aclanthology.org/W07-0812/
- Case-ending error rates: e.g. *Improving Arabic Diacritization by Learning to Diacritize and Translate* (arXiv 2109.14150); *Arabic Diacritization: Stats, Rules, and Hacks* (Darwish et al., 2017)
- Goweder & De Roeck 2001 (broken plurals ≈ 10% of running text); Boudelaa & Gaskell 2002 (≈ 41% of frequent plurals). https://faculty.uaeu.ac.ae/s_boudelaa/Boudelaa-Gaskell_Broken%20Plurals.pdf
- Ryding, *A Reference Grammar of Modern Standard Arabic*, Cambridge 2005 (verb forms, derived nouns, weak roots, case).
- al-Ghalayini, *جامع الدروس العربية* (حروف الجر، الإضافة، النعت).
- Obeid et al. *CAMeL Tools*, LREC 2020; Inoue, Khalifa, Habash, Findings of ACL 2022.
- Asgari et al. *MorphBPE*, arXiv 2502.00894; Alakeel et al. *Morphemes Without Borders*, LREC 2026; Hatch & Richardson, *Semitic Root Encoding*, ArabicNLP 2025.
- Yu et al. *MEGABYTE*, arXiv 2305.07185; Thawani et al. *Learn Your Tokens*, EMNLP Findings 2023.
