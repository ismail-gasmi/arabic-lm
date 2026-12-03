# Slides

[How Arabic Builds Meaning (PDF)](How_Arabic_Builds_Meaning.pdf): the COMP 560 presentation (15 slides).

Order: title · one root, many words · patterns (أوزان) · the linking tools · sentence types · parsing a sentence ·
method · the project's path · results · fixed-data results · evidence · the sentence reader · the audit ·
takeaway · questions.

## Live demo

From the repository root, with Python 3 and matplotlib installed:

```bash
python scripts/make_results.py
```

This regenerates all nine result tables and three figures from the saved run outputs. Open
[the regenerated scaling figure](../results/fig2_scaling_dev_bpc.png): root + pattern leads BPE by 0.088 bits per
character at 5M words and by 0.077 at 10M.
