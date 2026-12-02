# After the data fixes (punctuation split, sentence windows, tokenizers rebuilt): flat models, 5M words, 3 seeds

Same metrics as table 01 plus structure pairs (ال agreement, gender agreement, preposition + verb). Unseen words here = 2,684 dev occurrences of new words whose root and pattern are known. Source: results/raw/checkpoints/b2/*/summary.json and eval_b2.json.

| Model | Dev bits/char | Unseen words (bits/word) | Minimal pairs (%) | Structure pairs (%) | Training words |
|---|---|---|---|---|---|
| BPE-8k | 2.106 ± 0.003 | 29.93 ± 0.06 | 83.15 ± 0.48 | 88.02 ± 0.36 | 5000000 |
| Root+pattern | 2.018 ± 0.003 | 25.96 ± 0.06 | 87.22 ± 0.67 | 92.00 ± 0.55 | 5000000 |
| Root+pattern + grammar state input | 2.016 ± 0.003 | 25.95 ± 0.03 | 87.60 ± 0.75 | 92.72 ± 0.39 | 5000000 |
| Root+pattern + grammar labels as training target | 2.023 ± 0.002 | 25.98 ± 0.05 | 87.62 ± 0.19 | 93.00 ± 0.67 | 5000000 |
| Root+pattern + both | 2.013 ± 0.002 | 25.96 ± 0.03 | 87.78 ± 0.25 | 93.28 ± 0.51 | 5000000 |
