# Rule-based case assignment from Arabic grammar (no learning), on held-out treebank sentences

Coverage = share of case-bearing words the rules decide; accuracy on those. Nominative / accusative / genitive accuracy where available (0 = that rule set decides no word of that case). Sources: results/raw/s7_ud_test_eval.json, results/raw/structure_search/heldout4_metrics.json.

| System | Data | Word analysis | Coverage (%) | Accuracy (%) | Nom acc (%) | Acc acc (%) | Gen acc (%) |
|---|---|---|---|---|---|---|---|
| Rules: genitive (حروف الجر, إضافة, نعت) | PADT test (680 sent.) | gold word features | 42.83 | 99.24 | – | – | – |
| Rules: genitive (حروف الجر, إضافة, نعت) | PADT test (680 sent.) | CAMeL (plain text) | 41.62 | 96.6 | – | – | – |
| Sentence reader, high-precision rules only | held-out 1,000 sent. | gold word features | 45.17 | 98.16 | – | – | 98.16 |
| Sentence reader, high-precision rules only | held-out 1,000 sent. | CAMeL (plain text) | 44.02 | 94.38 | – | – | 94.38 |
| Sentence reader, all three cases | held-out 1,000 sent. | gold word features | 70.91 | 93.45 | 54.45 | 72.04 | 97.92 |
| Sentence reader, all three cases | held-out 1,000 sent. | CAMeL (plain text) | 66.62 | 88.37 | 47.71 | 61.54 | 93.92 |
