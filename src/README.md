# Code guide

Where each part of the project lives, and which code produces each result table in [`../results/`](../results/README.md).

## Folders
| Folder / files | What it is |
|---|---|
| `clean_corpus.py`, `splits.py` | Corpus cleaning, and the document-level 90/5/5 train / dev / test split |
| `morph.py`, `stem_pattern.py` | CAMeL Tools analysis: a word → root, pattern, clitics |
| `tok_bpe.py`, `tok_rp.py`, `rebuild_rp_v3.py`, `train_bpe8k_v3.py` | The two tokenizers: BPE-8k and root + pattern |
| `lm/` | The language model (`model.py`: RoPE, SwiGLU, tied embeddings; `pooled.py`: one position per word), training (`train.py`), unseen-word scoring |
| `lm/configs/` | One JSON config per model in the tables |
| `structure/` | The rule-based sentence reader: clause splitting, linking tools, sentence type, slots, case assignment |
| `diacritize/` | The trained character-level diacritizer (BiLSTM) |
| `tagger/` | The trained grammatical-role tagger |
| `word_analyzer/` | Our small word → root / pattern model |
| `store/`, `pronoun/`, `meaning/` | Sentence store, pronoun linker, and composing a word's meaning from root + pattern |
| `generate/` | Writing text from frames, question answering, and "the model writes, the reader checks" |
| `build_*.py`, `eval_*.py`, `extract_*.py` | Test-set builders and evaluations (minimal pairs, unseen words, analogies) |

## Which code produces which table
| Table | Produced by |
|---|---|
| 01 main 2×2 | `run_a5_suite.py` → `lm/train.py`, `eval_rp_pairs.py` |
| 02 clean data | `run_b2_suite.py`, `eval_b2_suite.py` |
| 03 scaling | `run_q4_scaling.py`, `run_v4_scaling.py`, `run_u3_scaling.py` (10M words, one seed each) |
| 04 tokenizers | `eval_tokenizers_v3.py`, `measure_tokenizers.py` |
| 05 grammar rules | `structure/eval_s3_ud.py`, `structure/eval_heldout4.py`, `structure/eval_hybrid_case.py` |
| 06 diacritizer | `diacritize/train_char_diacritizer.py`, `generate/eval_full_diacritizer.py`, `diacritize/eval_d2_grammar_fix.py` |
| 07 role tagger | `tagger/prepare_data.py`, `tagger/train.py`, `tagger/eval_t3.py` |
| 08 word analyzer | `word_analyzer/run_22_training.py`, `word_analyzer/eval_word_analyzer.py`, `word_analyzer/run_22r_qac.py` |
| 09 AraGPT2 reference | `eval_b3_aragpt2.py` |

Short codes in file names (a5, b2, q4, d1, t3, …) are experiment IDs; they match the folder names under
`results/raw/`. Many runner scripts also wrote a markdown run report and committed results; those steps
are harmless to skip.
