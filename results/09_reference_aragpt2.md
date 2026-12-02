# Reference point: a published Arabic model on the same dev text

Not a fair comparison: AraGPT2 has ~65× more parameters, saw ~8.5B training tokens, and was trained on Arabic Wikipedia, which may include this dev text. Our best models: 2.189 (table 01), 2.014 (table 02). Sources: results/raw/b3_aragpt2_dev_bpc.json, b3_aragpt2_dev_bpc_v2.json.

| Model | Text | Dev bits/char |
|---|---|---|
| AraGPT2-base (published, 135M params) | Task 08 dev windows | 1.6314 |
| AraGPT2-base (published, 135M params) | Task 11 sentence windows | 1.4435 |
