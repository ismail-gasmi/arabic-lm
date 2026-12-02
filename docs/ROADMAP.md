# Roadmap: the vision, and every step to get there

*Written 2026-11-23 with Ismail. This is the map; `PLAN.md` holds the details and history.
Each step becomes a task file in `plans/tasks/` only when its turn comes.*

## The vision in one paragraph
Read Arabic the way the grammar describes it, with small specialised parts working together instead of
one big model:
- **Words:** a word's meaning = the root's meaning + what its pattern and attachments add + where it
  sits in the sentence.
- **Sentences:** split at the linking tools; each clause is a جملة فعلية or a جملة اسمية, with its slots.
- **Store:** everything is kept as structured data, so meaning can be connected across sentences.
- **Answer and write:** answers and new sentences are produced from that store, with the rules
  guaranteeing correct form.
- **Later:** larger models only where they're really needed (deciding *what* to say).

## How meaning is built (the core idea)
| Layer | Gives | Example | Where it comes from |
|---|---|---|---|
| Root | the family of meaning | ك ت ب = writing | analyzer (CAMeL now; our own small model later) |
| Pattern (وزن) | a fixed transformation of that meaning | فاعِل = the one who does it; مَفْعول = the thing done; مَفْعَلة = the place; اِسْتَفْعَلَ = to seek / ask for it; تَفاعَلَ = to do it together | a table from grammar sources, checked by Ismail |
| Attachments | small fixed additions | ال = definite; و = and; بـ = with / by; ـه = his / it | the tokenizer's clitics |
| Sentence position | the word's job | فاعل = the doer; مفعول به = the receiver; مضاف إليه = the owner / whole; نعت = a description of the noun before it | the reader's rules (the ال gate, the tools, the slots) |

So "الكاتبُ" in "كتبَ الكاتبُ الرسالةَ" = writing (root) + the one who does it (فاعِل) + the specific one
(ال) + the doer in this sentence (فاعل) = "the writer, who did the writing here".
Caution: roots give the family, not always the exact meaning (كتيبة = a battalion), so the root is a strong
hint, and every stored meaning keeps a confidence.

## How it's stored
| List | One record = | Main fields |
|---|---|---|
| **Events** (جمل فعلية) | someone did something | verb root + pattern; doer; receiver; time and place; tense; negation; confidence |
| **Descriptions** (جمل اسمية) | something is something | مبتدأ; خبر (a word, a phrase, or a whole event: محمدٌ يكتبُ); opener (إنّ، كان); confidence |
| **Entities** | each person or thing mentioned | head noun, root, definiteness, gender, number; every record it appears in |
| **Links** | how records connect | event inside a description (as its خبر); clauses joined by و / فـ / ثم; pronouns → the entity they mean |

Grammar role and meaning role are stored separately: in كُتِبَ الدرسُ the grammar role is نائب فاعل but the
meaning role is the receiver; in مات الرجلُ the فاعل doesn't "do" anything.

## The working cycle (updated 2026-11-23)
Nova keeps working through every task whose dependencies are done and reviewed. When the planner checks
in, it writes a correction task `NR` for each finished task; corrections jump to the front of the queue.
Nova waits only when every remaining task depends on something not yet reviewed.
Queue order now (2026-11-26): **24R → 26 → 27 → 31**; **21** gets its task file after 24R (it needs a working tagger store).

## The steps
| Step | What | Built from | How it's measured | Status |
|---|---|---|---|---|
| done | Root + pattern tokenizer; small LMs; 5M and 10M words, 3 seeds | Tasks 02-16 | root+pattern beats BPE on every measure; the gap narrows slightly at 10M | done |
| done | Reader: clauses, tools, verb, type, slots, case (rules + small classifier) | Tasks 09-14 | per step vs the treebank; case 70-94% depending on the case | done |
| done | Writer v1, transformations, single-sentence QA | Task 13 | case endings 82.5% on 94% of words; QA 89.7% (lost to word overlap) | done |
| **17** | Trained diacritizer; does grammar fix its case endings? | Task 17 | DER / WER on the Fadel benchmark | done: 4.11 ± 0.07% DER (val, 3 seeds); grammar endings made it worse |
| 17R … | Reviews and corrections, written whenever the planner checks in | planner | – | ongoing |
| **18** | **Meaning of a word = root + pattern + attachments + role** | a pattern-meaning table (sourced, checked by Ismail); root meanings from the lexicon | can the composed meaning pick the right gloss for words the system never saw? (multiple choice, vs chance and vs word vectors) | done (Task 18, 18R) |
| **19** | **Store v1:** events, descriptions, entities, links, for whole paragraphs | reader frames | completeness (every word in exactly one place), and Ismail's check of 40 paragraphs | done (store v3, 19R-19R4) |
| **20** | **Linker v1:** pronouns (attached ـه ـها, hidden in the verb, separate هو هي) → the entity they mean | agreement rules (gender, number) + a small classifier | Ismail's 50-item sheet (no free gold data for Arabic pronoun linking) | done (Task 20, 20R) |
| **21** | **Understanding across sentences:** "who did X?", "what did Y do?" where the answer is in a different sentence | store + linker + answerer | vs a small language model of the same total size given the same passage; pre-registered | waits for 20R |
| **22** | **Our own small word analyzer** (word → root, pattern, clitics), replacing CAMeL inside the team | trained on CAMeL's analyses + the Quranic gold roots | root accuracy vs CAMeL and vs the gold; speed | done: test root 89.71% vs CAMeL labels; QAC gold 76.63% vs CAMeL 77.85% (paired test: below CAMeL overall, p=0.0015) (22R done) |
| **23** | **Writing v2:** a language model proposes, the reader checks and fixes grammar | Task 11 models + reader + writer | grammar violations per 1,000 words before vs after fixing; human text as the ceiling | done, negative: with held-out rules the reader pick does not reduce violations on any of the 4 rules; checker flags human text at 40.75/1k; reranking adds 0 pp clause completion (23R) |
| **24** | **Trained role tagger** (doer / receiver on plain text, replacing the rules where they are weak) | PADT train + CAMeL / Task 22 features | doer / receiver precision and recall in setting C vs the reader and store v3 (`store_gate_v3.json`) | T1-T3 done: word role acc 88.23% vs reader 44.79% (dev, 1 seed); the store rebuild was not a real setting-C store; 24R open |
| **25** | **Scale up:** bigger language model on a GPU (Kaggle), and a larger model for choosing what to say | everything above | the same measures at ~10M+ parameters | needs a Kaggle token |
| **26** | **Attention shaped by Arabic structure:** local 3-word heads, a clause bias, and a head trained to look at each word's governor (Arabic is head-first, so governors come earlier) | Task 11 setup + rule reader links | dev bits/char, unseen words, minimal and structure pairs vs `rp_flat_v2`, 3 seeds; how much the untrained model already attends to grammar | queued after 24 (task file written) |
| any time | Ismail's inputs | – | rules review, frames review, intensity ranking, textbooks | waiting |

The claim the whole roadmap builds toward:
> "For questions about who did what in an Arabic text, a team of small Arabic-aware parts matches or
> beats a single small model of the same total size, and every answer can be traced back to the
> sentence, the words, and the rules that produced it."

## Fine-tuning track (added 2026-11-25; details in `PLAN_FINETUNE.md`)
| Step | What | Status |
|---|---|---|
| **27** | LFM3-1.7B: honest tokenizer comparison (same text, same metric), then the baseline eval | queued after 24 and 26; textbook test set blocked on Ismail |
| **28** | LoRA, Thinking Machines recipe (all layers incl. MLP, rank 32, ~10× LR, small batch) | after 27; needs the GPU (coming) |
| **29** | Greedy model soup of 3-5 LoRA runs | blocked: as 28 |
| **30** | Speculative decoding: tiny draft model, and root/pattern rules as a free draft | blocked: as 28 |
| **31** | Rules write the تشكيل first, then a trained corrector that knows each rule's track record | after 26; training-heavy |
