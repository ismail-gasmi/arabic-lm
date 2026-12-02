# Restoring diacritics (تشكيل) on the Fadel et al. Tashkeela benchmark, validation set

Diacritic error rate (DER, %, lower is better), excluding characters with no diacritic, with and without the final (case) ending. The trained model was trained only on the benchmark's own training split. Published systems report numbers on the test split, which this project has not opened, so they are not listed here. Sources: results/raw/generate/full_diacritizer_val_eval.json, results/raw/checkpoints/d1/*/eval_val.json, results/raw/generate/grammar_fix_fadel_val_eval.json.

| System | DER with case ending | DER without case ending | Seeds |
|---|---|---|---|
| CAMeL analyzer (its own endings) | 40.64 | 33.1 | 1 |
| CAMeL stems + our grammar-rule endings | 36.09 | 31.53 | 1 |
| Trained character model (BiLSTM) | 4.11 ± 0.07 | 3.31 ± 0.04 | 3 |
| Trained model, endings overwritten by high-precision rules | 5.59 | 3.91 | 1 |
