# Main result: tokenizer × reading unit (5M training words, 3 seeds)

Dev bits per character (lower is better), unseen-word bits per word in context (lower is better), root×pattern minimal pairs v2 accuracy (higher is better). Mean ± sd over seeds 101-103. Source: results/raw/checkpoints/a5/*/summary.json and rp_pairs_v2_eval.json.

| Model | Total params | Dev bits/char | Unseen words (bits/word) | Minimal pairs (%) | Training words |
|---|---|---|---|---|---|
| BPE-8k, flat | 1877120 | 2.193 ± 0.010 | 31.70 ± 0.09 | 82.33 ± 0.55 | 5001216 |
| BPE-8k, pooled | 2091776 | 2.268 ± 0.002 | 32.87 ± 0.19 | 81.98 ± 0.35 | 5001216 |
| Root+pattern, flat | 2014336 | 2.188 ± 0.003 | 30.76 ± 0.10 | 86.90 ± 0.52 | 5001216 |
| Root+pattern, pooled | 2228992 | 2.189 ± 0.005 | 31.81 ± 0.07 | 86.63 ± 0.40 | 5001216 |
