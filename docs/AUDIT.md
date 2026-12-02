# Independent audit: Arabic LM (`projects/arabic-lm/`)

*Auditor: Claude Code (arabic planner session), Nov 12, 2026. Branch `claude/audit`, based on
`main` at `789d7ca`. Scope: the code in `projects/arabic-lm/`, the task files in `plans/tasks/`
and the reports in `reports/`. I checked claims against the **code and the committed result
files**, not against the reports.*

**What I could and couldn't check.** The corpora, tokenizers and model checkpoints (`*.pt`) are
git-ignored and live only on EZMO, so I couldn't recompute any model number. Ismail asked me
not to download anything or re-run on the laptop. So step 4 of the audit (a small re-run) was
**not done**. Instead, the fixes on this branch make the re-run Nova does on EZMO a fair one.
What I *did* re-run: the sound-intensity statistics (pure Python; the input is committed), and
the new unit tests below.

---

## 1. How the code fits together

```
raw Tashkeela zip, Wikipedia parquet
  └─ src/clean_corpus.py ──────────── data/clean/*.txt (Arabic letters, harakat, basic punctuation)
       └─ src/splits.py ───────────── data/splits/{train,dev,test}_{wiki,tashkeela}.txt
            │                          split by DOCUMENT 90/5/5, duplicate lines removed across splits;
            │                          results/splits_manifest.json lists the document ids
            └─ src/extract_unseen_dev.py ── results/unseen_words_dev.json
                                       (dev words seen ≥2× in dev and NEVER in any train split)

morphology (CAMeL Tools)
  src/morph.py         analyzer + MLE disambiguator; keeps only analyses that match written harakat
  src/stem_pattern.py  one analysis → (root, stem pattern, proclitics, enclitic)
  src/census_full.py   counts every root/pattern/clitic over train → data/census_full.json
  src/eval_roots.py    CAMeL roots vs the Quranic Arabic Corpus gold roots

tokenizers (all trained on train splits only)
  src/tok_bpe.py       byte-level BPE (8k/16k/32k), add_prefix_space=False
  src/tok_morphbpe.py  CAMeL "d3tok" pre-split at clitic boundaries, then BPE inside pieces
  src/tok_rp.py        word → [PRO:…] [R:root] [P:pattern] [ENC:…], or a whole-word token for the
                       500 commonest particles, or 2k fallback BPE pieces. 9,072 tokens
                       (3,741 roots, 2,780 patterns). Uses CAMeL at encode time.
  src/measure_tok.py   tokens/word, round trip, root integrity → results/tokenizers_dev.json

language models
  src/lm/data.py       cuts text into 128-word windows (same windows for every arm).
                       flat: tokens of " ".join(window); pooled: ≤8 tokens per word + EOW
  src/lm/model.py      flat GPT decoder (RMSNorm, RoPE, SwiGLU, tied embeddings)
  src/lm/pooled.py     word-pooled model: sum of a word's token embeddings → global decoder over
                       words → 1-layer local decoder that emits the next word's tokens + EOW.
                       Variants: pattern_mode free/features/operator; root_mode free/
                       compositional/tree_intensity
  src/lm/train.py      1 epoch over the first N words of train_wiki; every 200 steps: dev
                       bits/char + unseen-word bits/word → results/smoke*/<arm>.jsonl and
                       results/checkpoints/<arm>/summary.json
  src/lm/configs/*.json one file per arm; scripts/overnight_03.sh, src/run_t3_scaling.sh run them

evaluations of models
  src/lm/eval_lm.py          dev bits/char; (old) unseen bits/word
  src/eval_unseen_types.py   unseen words split into (i) root+pattern known, (ii) root unknown,
                             (iii) fallback
  src/build_rp_pairs.py → data/gold/rp_pairs_dev.jsonl;  src/eval_rp_pairs.py → results/rp_pairs_eval_*.json
  src/build_analogies.py, src/eval_analogies.py, src/eval_t6_all.py   (task 04 pattern arms)
  src/eval_t4_tree_intensity.py                                        (task 07 tree arm)

letter-meaning statistics (no language model involved; the src/test_*.py files are ANALYSIS
scripts, not unit tests)
  src/build_meaning_measures.py   root vectors (word2vec on train_wiki; learned LM embeddings) and
                                  gloss tags (keyword lists matched against CAMeL's English glosses)
  src/test_h1_letter_meaning.py, src/test_robustness_h1.py, src/test_h2_h3_submorphemes.py,
  src/test_letter_class_families.py, src/eval_root_trees.py   permutation tests
  src/letter_classes.py           letter classes + the "sound weight" formula
  src/build_synonym_groups.py     41 hard-coded synonym groups with intensity ranks + permutation test
```

In one sentence: text is cleaned and split by document. Three tokenizers turn words into
pieces. Small decoders (flat over pieces, or pooled with one position per word) train on the
first 2M or 5M words of Wikipedia, and get scored on dev bits/char, on dev words never seen in
training, and on 1,000 root × pattern minimal pairs.

---

## 2. The five headline claims, traced to code and files

| Claim | Script | Result file | Report matches file? | Valid evidence? | Confidence |
|---|---|---|---|---|---|
| (a) RP cuts unseen-word error ~14% (33.1 vs 38.3 bits/word) | `lm/train.py` → `lm/eval_lm.py::evaluate_unseen_words_bpw` | `checkpoints/smoke5m/{rp_pooled,bpe8k_flat}/summary.json`: 33.076 vs 38.2733 | **Yes** | **No.** The metric is biased against flat models (§3.1). The RP-specific part is ~1 bit (≈3%) | **Low** |
| (b) 0.44M rp_pooled beats 4.0M BPE on unseen words | `src/run_t3_scaling.sh` → `lm/train.py` | `checkpoints/scaling/*/summary.json`: 32.98 vs 41.33 | **Partly.** T3 matches the files. The 04-T5 summary's "32.86 vs 37.98" **appears in no committed file** | **No.** Same biased metric; flat unseen BPW doesn't improve with size and gets *worse* during training; rp_pooled_05m saw 3.69M words, not 5M | **Low** |
| (c) Minimal pairs 92.8% vs ~86.8% | `src/build_rp_pairs.py`, `src/eval_rp_pairs.py` | `results/rp_pairs_eval_t7.json`: 92.80 vs 86.20 (bpe8k_flat) / 86.77 (bpe8k_pooled) | **Yes** (the "86.8" is the pooled control's 86.77 rounded, or rp_pooled's own (b) score; reports use 86.2 / 86.77 / 86.8 interchangeably) | **Partly.** 76% of "same-root" distractors don't contain the root (§3.3). Type (c) is trivial | **Low** overall; **medium** for the type-(b) sub-result |
| (d) Sound weight predicts intensity (rho 0.166, p 0.021) | `src/build_synonym_groups.py` | `results/sound_intensity_eval.json`: 0.16601, p 0.021 | **Yes.** I re-computed it independently: rho +0.1660, p ≈ 0.022 | **No.** The intensity ranks were written by the agent after it had fixed the weight formula (§3.4) | **Low** |
| (e) Letter meaning: ش, خ, غ | `src/test_robustness_h1.py`, `src/test_h1_letter_meaning.py` | `results/letter_robustness_tests.json`, `results/h1_letter_meaning.json` | **Yes** (ش 0.1783 vs 0.1367, Holm p<1e-4; خ 0.2021 vs 0.1579, Holm 0.012; غ 0.1968 vs 0.1503, Holm 0.030) | Methods are reasonable; see §3.5 | **Medium** for خ; **low-medium** for ش, غ |

Other numbers the reports lean on:
- **"Zero seed variance" (07-T4)** is a bug, not a result (§3.2).
- **"Tree arm beats baseline, 2.1766 vs 2.1882 bits/char"** is a single seed (the "second seed" was
  the same seed), 0.012 apart. The 2M-word seed spread for rp_pooled was 0.008. **Low.**
- **"Learned intensity axis rho +0.35"** is circular (§3.4). **Not evidence.**

---

## 3. Problems found

### 3.1 Unseen-word scoring is biased against flat models — WRONG (fixed on this branch)
`lm/eval_lm.py::evaluate_unseen_words_bpw` scores each unseen word **alone**:
- **Flat arms:** the word is encoded *without* its leading space. Training text is
  `" ".join(window)` with byte-level BPE and `add_prefix_space=False`, so in training every word
  after the first carries its space inside its first piece. The scored token sequence is one the
  model almost never saw. It is also preceded by token id 0, which is `<pad>` in the BPE
  tokenizers, a token the model never sees as context.
- **Pooled arms:** the word is predicted from the start-of-window vector, which *is* in-distribution
  (every training window starts that way).

Signs in the result files that this is a measurement artefact:
- The flat unseen score gets **worse while the model gets better**. bpe8k_flat_2m: unseen BPW
  36.82 at the first eval, 42.46 at the end, while dev bits/char fell to 2.109
  (`results/scaling/bpe8k_flat_2m.jsonl`).
- Bigger flat models aren't better on it: 38.88 (0.44M), 42.46 (2.0M), 41.33 (4.0M).
- It's noisy for flat models only. Seeds 13/14/15 at 2M words: bpe8k_flat 42.25 / 38.71 / 41.16
  (spread 3.5 bits); bpe8k_pooled 34.22 / 34.27 / 34.34; rp_pooled 33.29 / 33.88 / 33.31.

`src/eval_unseen_types.py` (the "in context" version) has a different bug: it encodes each word
separately and concatenates the pieces, **deleting every space** in the window. Flat models are
again scored on text unlike their training data. It also scores pooled words longer than 8 tokens
on their first 8 only, and skips flat occurrences past token 512, so the two arms average over
different occurrences.

**What survives:** pooled-vs-pooled is a fair comparison under the old metric, because both
arms are equally in-distribution. **rp_pooled beats bpe8k_pooled by 0.4-1.0 bits/word on every
seed** (2M words: 33.29/33.88/33.31 vs 34.22/34.27/34.34; 5M words: 33.08 vs 34.05). That ~1-bit,
~3% gap is the real root + pattern effect so far. The other ~4 bits of the "14%" headline
are flat-vs-pooled, and may be mostly the artefact.

**Fix (this branch):** `src/lm/unseen_scoring.py` scores every arm in context. Flat arms use the
exact training encoding, pooled arms use the whole window. Each arm pays for the word plus one
word boundary. Every arm scores the same occurrences, and skips are counted. `compare_arms()`
averages over the intersection only. `train.py` logs the new score and keeps the old one as
`unseen_bpw_isolated_legacy`. `eval_unseen_types.py` uses the same scorer.

### 3.2 The seed in the config file is ignored — WRONG (fixed on this branch)
`lm/train.py` called `torch.manual_seed(args.seed)` with `--seed` defaulting to 13, and never read
the `"seed"` field in `src/lm/configs/*.json`. `rp_pooled_tree_s42.json` says `"seed": 42`, but that
run used 13. Its log (`results/smoke/rp_pooled_tree_s42.jsonl`) matches s13 at every step: same
training loss (2.9522, 2.6468, …), same dev bits/char, same unseen BPW. Only wall time and RAM
differ, so it was a real second run with the same seed. Commit `7fd6513` and 07-T4 call this "zero
seed variance verified across all metrics". That conclusion is wrong. `rp_pooled_comp_s42.json` and
`rp_pooled_free_s42.json` have the same problem if they were run without `--seed`.

**Fix:** `src/lm/run_config.py::resolve_seed()` uses the config seed when `--seed` is absent,
refuses a CLI/config conflict, and refuses an arm name `…_s42` that doesn't match the seed. The
seed is written into every log line and `summary.json`. The DataLoader now has a seeded generator,
so `--resume` replays the same order. Before, a resumed run re-shuffled with a new random state
and then skipped the first N batches of the *new* order, so some windows were seen twice and
others never.

### 3.3 Minimal-pair test: most "same root" distractors aren't same-root — WRONG (not fixed here)
`src/build_rp_pairs.py` builds distractor (a) with `reconstruct_surface_from_rp(prc, root, cand_pat, enc)`
**without checking that the candidate pattern has a slot for every radical** (it checks this for (b)
but not for (a)). When the pattern has fewer slots, radicals silently disappear and a different real
word comes out.

Count over `data/gold/rp_pairs_dev.jsonl`: **760 of 1,000 "same root" distractors don't contain the
target root's letters in order.** Examples: المركز (ر.ك.ز) → "الري"; لاعب (ل.ع.ب) → "لو";
نسبة (ن.س.ب) → "إنابة".

Other problems with this test:
- **Type (c)** ("fake root") uses letter strings like المضظغ. Every arm gets 99.7-100%, which
  pads the "overall" average.
- **179 of 1,000 targets are the first word of the sentence.** A flat model can't score a
  sentence's first token, so for those items flat arms compare only the remaining pieces. Pooled
  arms score the whole word.
- The 50-item check sheet (`data/gold/rp_pairs_check_50.tsv`) has not been checked by Ismail.

**What survives:** type (b), same pattern with a different root, looks correctly built in the items
I sampled. On it, rp_pooled 86.8% vs bpe8k_flat 78.2% vs bpe8k_pooled 78.7% (5M words, one seed).
That is the most meaningful number in this test. **Medium** confidence, pending a rebuilt (a) and
real seeds.

### 3.4 Sound intensity: the labels aren't independent — WRONG as evidence
- The intensity ranks in `src/build_synonym_groups.py` (`proxy_intensity_rank`) were **typed into
  the code by the agent**. The `ismail_intensity_rank` column in `data/gold/synonym_groups.tsv` is
  empty. al-Furuq describes differences between near-synonyms; it does not give ranks.
- Timeline: 07-T0 (commit `20ed4b0`, 10:16) fixed the weight formula *and* listed example weights
  from the same groups (خ.ض.م = 2 < ق.ض.م = 3 < ق.ص.م = 4). The ranks were written 23 minutes
  later (`ab83b8a`, 10:39) by the same agent. The person ranking intensity knew which roots the
  hypothesis favours.
- The statistics themselves are fine. I re-ran them in pure Python: rho +0.166, p ≈ 0.022. They
  stay at p < 0.05 when any one group is dropped (range 0.009-0.042), and when each heavy letter
  counts once (p ≈ 0.036). Clean arithmetic on labels that weren't made blind.
- **The 07-T4 "learned intensity axis, rho +0.35" is circular twice over.** The model's root vector
  includes an embedding indexed by the very sound weight (`root_mode="tree_intensity"`).
  `eval_t4_tree_intensity.py` then fits the "intensity direction" as the mean of high-rank /
  high-weight roots minus low ones, **using the evaluation labels**, and correlates projections
  with those same labels.

### 3.5 Letter meaning (ش, خ, غ) — SHAKY but honest
- The numbers match the files. The method is sound: permutation nulls matched on the OCP
  (no-repeated-place) constraint, Holm correction across 28 letters, plus a leave-top-10-families-out
  test and a frequency-matched null for خ.
- **خ** was pre-registered and survives the frequency-matched null (d = 3.41). **ش and غ came
  out of an exploratory 28-letter sweep** and were *not* re-tested with frequency matching. Rare
  roots tend to have higher pairwise word2vec similarity, so frequency matters here.
- The "LOFO" check for خ at position 3 gives exactly the same observed value as without LOFO
  (0.2537, n = 36). Removing the top-10 families removed **nothing** from that subset. The report
  counts it as "survived".
- "d" in these tables is a z-score against the permutation null, not a standardized effect size.
- All of it comes from one corpus (Wikipedia train) and one embedding method. The gloss-tag result
  depends on keyword lists the agent chose (e.g. SOFT_POROUS includes "chew" and "munch", which
  matches the classical خضم/قضم example it was meant to test).

### 3.6 Unfair comparisons and other issues
| Issue | Where | Effect |
|---|---|---|
| Words seen differ under the 40-min cap | 2M smoke runs: flat 2.00M words, rp_pooled 1.36M, bpe8k_pooled 1.58M | Flat arms trained on 30-45% more text. Favors flat on bits/char |
| Scaling arm didn't finish | `rp_pooled_05m`: 3.69M words (log) vs 5.0M for flat; `rp_pooled_2m` 4.89M | Unequal data in claim (b) |
| Compute not matched | pooled arms ~3× slower (565 vs 1,790 words/s) | "same size" ≠ same compute; never stated |
| Dev bits/char: first token of each flat window is never scored, but its characters are counted | `lm/data.py` | Small bias *for* flat (~1 of ~280 tokens) |
| Pooled words > 8 tokens are truncated in training and dev BPC, and never counted | `lm/data.py` (`truncated_words` is never logged) | Unknown-size bias *for* pooled |
| RP tokenizer uses CAMeL's lexicon at encode time | `tok_rp.py` | Fine by design, but the comparison is "model + morphological analyzer" vs "model alone". Say so |
| RAM above the 3.5 GB limit | rp_pooled 4.2-5.0 GB peak (`summary.json`) | Rule broken. EZMO may swap, which slows those arms |
| Log files are appended to, not replaced | e.g. first line of `rp_pooled_tree_s13.jsonl` is from an earlier run (unseen_bpw 0.0) | Plots can mix runs |
| "Unit tests" that assert the hoped-for result | `tests/test_t4_results.py`, `test_h1_results.py`, `test_h2_h3_results.py`, `test_t2_results.py`, `test_robustness_results.py`, `test_letter_class_eval.py` | They read committed JSON and assert e.g. "dev BPC should improve upon baseline", "rho > 0.30". They test no code and would fail if the experiment came out the other way. Delete them or turn them into schema checks |
| Reported numbers not in any file | 04-T5: "32.86 BPW vs 37.98 BPW" | Can't be traced; probably copied wrongly |

**Leakage checks (code read, data not re-verified):** no problems found.
- The split is by document, with exact-duplicate lines removed across splits (`splits.py`, 4 tests).
- Unseen dev words are checked against **all** train text (95M words), not just the 2-5M a model saw.
- Every tokenizer and the RP vocabulary are built from train splits only.
- Minimal-pair targets come from dev; distractors (a) and (b) are required to occur in train.

---

## 4. Solid / shaky / wrong

**Solid**
- The data pipeline: document-level split, line dedup, licenses recorded, unseen list built against
  all of train.
- The RP tokenizer v2 as an engineering object. *Per the 03-T2 report; I couldn't re-check it
  without the tokenizer files:* 100% round trip on dev, root integrity ~99%, fallback 5.5%
  (Tashkeela) / 16.5% (Wikipedia; above the 10% target).
- The pooled model is causal (checked in code). The global decoder input is shifted by one word,
  and attention in both decoders uses a causal mask, so a word never sees itself.
- In-domain dev bits/char at 5M words: rp_pooled 2.188 ≈ bpe8k_flat 2.200, with bpe8k_pooled worse
  at 2.271. The reports' "no size advantage in-domain" is the honest reading.
- **rp_pooled < bpe8k_pooled on unseen words by 0.4-1.0 bits/word across 3 seeds** (pooled vs
  pooled is a fair comparison under the old metric).

**Shaky**
- Minimal pairs type (b): rp_pooled +8 points, one seed.
- خ letter signal: survives several controls; one corpus, one method.
- ش, غ: exploratory, not frequency-controlled.
- Tree arm's 0.012 bits/char gain: one real seed.

**Wrong**
- The 14% and ">9× parameter efficiency" unseen-word claims (biased metric).
- "Zero seed variance" (seed bug).
- Minimal-pair type (a) as "same root" (76% aren't).
- Sound intensity "confirmed" (non-blind labels), and the learned "intensity axis" (fitted on its own labels).
- 04-T5's 32.86 / 37.98 (not in any file).

---

## 5. The 3 most important fixes

1. **Re-score unseen words fairly, then re-run the comparison with real seeds.** *Done on this
   branch:* `src/lm/unseen_scoring.py`, wired into `train.py` and `eval_unseen_types.py`.
   - Nova should re-score the existing checkpoints on EZMO with `eval_unseen_types.py`, which now
     writes per-occurrence bits and `bpw_common` (the mean over occurrences every arm scored), for
     bpe8k_flat, bpe8k_pooled and rp_pooled at 5M words.
   - Then train 3 seeds each.
   - Report rp_pooled vs bpe8k_pooled as *the* root + pattern result, and flat vs pooled separately.
2. **Fix seeds and redo every "_s42" run.** *Done on this branch:* `src/lm/run_config.py`; the seed
   is now logged. Retract "zero seed variance". Re-run `rp_pooled_tree_s42` (and comp/free s42),
   and only then compare the tree arm with the baseline.
3. **Rebuild the minimal-pair set, and get independent labels before any meaning claim.** *Not done
   here; for a task.*
   - In `build_rp_pairs.py`, require the candidate pattern to have a slot for every radical, and
     re-analyze each distractor to confirm its root.
   - Drop items whose target is the sentence's first word.
   - Report type (c) separately, not in the overall average.
   - Have Ismail check the 50-item sheet.
   - For sound intensity: Ismail (or a published source) ranks the 41 groups **without seeing the
     weights**. Until then, don't call H-intensity "confirmed".

Also: delete or rewrite the result-asserting "tests" (§3.6); log truncated words and words seen;
keep pooled runs under 3.5 GB (smaller batch) or record that they ran over.

---

## 6. Changes on branch `claude/audit` (no results files touched)

| File | Change |
|---|---|
| `src/lm/run_config.py` (new) | `resolve_seed()`, `seed_everything()` |
| `src/lm/unseen_scoring.py` (new) | In-context unseen-word scoring shared by all arms; `compare_arms()` intersection |
| `src/lm/train.py` | Uses the config seed; seeded DataLoader order; new unseen score + legacy score + skip counts + seed in logs and `summary.json`; writes `unseen_occurrences.json` |
| `src/eval_unseen_types.py` | Old flat/pooled scorers replaced by the shared one; per-occurrence bits; `bpw_common` per group |
| `tests/test_audit_seed.py` (new) | 7 tests, incl. "the committed s42 config now resolves to 42" |
| `tests/test_audit_unseen_scoring.py` (new) | 6 tests: span logic, position-0 rule, intersection, and two tests that demonstrate the old bugs |
| `tests/test_audit_unseen_torch.py` (new) | 4 torch tests: per-word costs add up exactly to the model's own loss for flat and pooled; both arms score identical occurrences; >8-token words are skipped, not truncated |

**Test status.** The 13 torch-free tests pass on the laptop (run with a small runner, since pytest
isn't installed there). **The 4 torch tests and the existing suite have not been run** (no torch
on the laptop). Nova should run `pytest projects/arabic-lm/tests -q` on EZMO first and paste the output.
