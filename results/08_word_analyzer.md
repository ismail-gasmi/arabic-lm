# Our small trained word analyzer (word → root, pattern), one word at a time, no context

Accuracy against CAMeL's labels on held-out word types, and against hand-checked Quranic roots (CAMeL's own accuracy alongside). Source: results/raw/word_analyzer/eval_test.json.

| Test set | Words | Root exact (%) | Pattern (%) | CAMeL root (%) |
|---|---|---|---|---|
| Held-out word types (never seen in training) | 12745 | 89.71 | 89.29 | – |
|   of which: stem never seen in training | 5808 | 84.71 | 84.47 | – |
| Quranic Arabic Corpus gold roots | 7156 | 76.63 | – | 77.85 |
