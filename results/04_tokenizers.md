# Tokenizers used in the final models (200k dev words)

Fallback = share of words the root+pattern tokenizer can't analyze (names, loanwords) and splits with a small BPE instead. Root integrity (earlier tokenizer study, dev_wiki): share of words with a real root whose root letters stay in one token: BPE-8k 17.75%, root+pattern 98.94%. Sources: results/raw/b0_tokenizers_v3_comparison.json, results/raw/tokenizers_dev.json.

| Tokenizer | Vocabulary | Tokens per word | Fallback (%) | Round trip (%) |
|---|---|---|---|---|
| bpe8k_v3 | 8192 | 2.01 | 0.0 | 100.0 |
| rp_v3 | 9231 | 2.351 | 8.84 | 100.0 |
