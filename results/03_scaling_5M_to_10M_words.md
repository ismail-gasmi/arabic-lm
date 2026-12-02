# Doubling the training data (3 seeds each)

Root+pattern stays ahead on every metric at 10M words; the gap narrows slightly (dev bits/char gap 0.088 → 0.077). Source: results/raw/checkpoints/{b2,q4,v4,u3}/.

| Model | Training words | Dev bits/char | Unseen words (bits/word) | Minimal pairs (%) | Structure pairs (%) | Words seen |
|---|---|---|---|---|---|---|
| BPE-8k | 5M | 2.106 ± 0.003 | 29.93 ± 0.06 | 83.15 ± 0.48 | 88.02 ± 0.36 | 5000000 |
| BPE-8k | 10M | 2.003 ± 0.005 | 29.24 ± 0.12 | 85.59 ± 0.80 | 91.04 ± 0.23 | 10000000 |
| Root+pattern | 5M | 2.018 ± 0.003 | 25.96 ± 0.06 | 87.22 ± 0.67 | 92.00 ± 0.55 | 5000000 |
| Root+pattern | 10M | 1.926 ± 0.004 | 25.36 ± 0.09 | 89.08 ± 0.71 | 93.70 ± 0.37 | 10000000 |
