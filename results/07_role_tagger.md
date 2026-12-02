# Finding grammatical roles on plain text (PADT dev, CAMeL word analysis), seed 101 only

Role = فعل/فاعل/مفعول به/مبتدأ/خبر/مجرور/مضاف إليه/نعت/... per word; case = nom/acc/gen/none. Single seed; preliminary. Source: results/raw/tagger/t3_evaluation.json.

| System | Role accuracy (%) | Case accuracy (%) | Subject (فاعل) (%) | Object (مفعول به) (%) |
|---|---|---|---|---|
| Rule reader | 44.79 | 68.05 | 55.44 | 31.07 |
| Trained tagger (with rule hints) | 88.23 | 92.71 | 76.23 | 60.19 |
| Trained tagger (no rule hints) | 88.36 | 92.57 | 78.57 | 55.62 |
