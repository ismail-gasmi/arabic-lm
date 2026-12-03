# Roots, Not Pieces

**Root-and-pattern tokenization for small Arabic language models**

Mohamed Ismail Gasmi · COMP 560 Artificial Intelligence · UNC–Chapel Hill

[Paper PDF](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Presentation slides](slides/How_Arabic_Builds_Meaning.pdf) · [Live results demo](slides/README.md) · [Results](results/README.md)

## Research question

Can a small Arabic language model generalize better when its tokens encode roots and patterns? The words كاتِب (*kātib*, writer) and مَكْتوب (*maktūb*, written) share the root ك ت ب (*k-t-b*). A root-and-pattern tokenizer gives the model a shared root token for both words and a separate pattern token for each form.

We used CAMeL Tools to extract roots, patterns, and clitics, with BPE fallback for words the tokenizer could not analyze. We compared this tokenizer with an 8k BPE baseline using roughly 2M-parameter decoder transformers. Each matched comparison used the same Arabic Wikipedia training words and three seeds (101–103).

## Results

On the cleaned 5M-word setup, root-and-pattern tokenization lowered development bits per character by **4.2%** and bits per unseen word by **13.3%**. The unseen-word comparison covers 2,684 development occurrences whose roots and patterns were known.

| Metric at 5M words | BPE-8k | Root + pattern |
| --- | ---: | ---: |
| Development bits per character ↓ | 2.106 ± 0.003 | **2.018 ± 0.003** |
| Unseen-word bits per word ↓ | 29.93 ± 0.06 | **25.96 ± 0.06** |
| Root-and-pattern minimal-pair accuracy ↑ | 83.15 ± 0.48% | **87.22 ± 0.67%** |
| Grammar minimal-pair accuracy ↑ | 88.02 ± 0.36% | **92.00 ± 0.55%** |

Values are mean ± sample standard deviation across three seeds. [5M results and ablations](results/02_clean_data_5M_words.md) · [10M comparison](results/03_scaling_5M_to_10M_words.md)

<img src="results/fig2_scaling_dev_bpc.png" width="620" alt="At 5M words, development bits per character are 2.106 for BPE and 2.018 for root plus pattern. At 10M, they are 2.003 and 1.926. Lower is better.">

- **Scaling.** Doubling the data narrowed the development gap from 0.088 to 0.077 bits per character.
- **Word pooling.** In the earlier 5M setup, using one model position per word cost BPE 0.075 bits per character. The root-and-pattern score changed by 0.001. [Pooling comparison](results/01_main_2x2_5M_words.md)
- **Grammar rules.** The genitive rules covered 41.6% of eligible words at 96.6% accuracy with plain-text inputs. A learned diacritizer and role tagger performed better on their respective tasks. [Case assignment](results/05_grammar_rules_case_endings.md) · [Diacritization](results/06_diacritizer.md) · [Role tagging](results/07_role_tagger.md)

The language-model findings cover small CPU-trained models on one corpus. Root-and-pattern tokenization requires an external analyzer, uses a larger vocabulary, and produces more tokens per word than this BPE baseline. The role tagger used one seed, and the diacritization results are from the validation split. [Tokenizer comparison](results/04_tokenizers.md) · [Evaluation audit](docs/AUDIT.md)

## Reproduce the reported tables and figures

From the repository root, with Python 3 available:

```bash
python -m pip install matplotlib
python scripts/make_results.py
```

The script reads the checked-in [raw run outputs](results/raw/) and regenerates nine Markdown tables, their CSV copies, and three figures. Open [the main 5M table](results/02_clean_data_5M_words.md) and [the scaling figure](results/fig2_scaling_dev_bpc.png) to see the paper’s headline comparison. This workflow regenerates results from saved metrics without training models or loading checkpoints.

## Training code and data

Install the modeling dependencies with `python -m pip install -r requirements.txt` and CAMeL resources with `camel_data -i light`. The [code guide](src/README.md) maps each paper result to its training and evaluation scripts.

For a fresh training run, you’ll need the original corpora, prepared splits, tokenizer artifacts, and evaluation inputs. See [data sources and licenses](data/LICENSES.md) for Arabic Wikipedia, Arabic-PADT, Tashkeela, and the other evaluation sources. The pipeline, in order:

1. Data: download Arabic Wikipedia (`amitness/wikipedia_ar` on Hugging Face) and Tashkeela, then run `src/clean_corpus.py` and `src/splits.py`.
2. Tokenizers: `src/tok_bpe.py`, `src/census_full.py`, `src/tok_rp.py`.
3. Models: `src/run_a5_suite.py` (table 01); `src/run_b2_suite.py` and `src/eval_b2_suite.py` (tables 02–03). A single run: `src/lm/train.py --config src/lm/configs/<model>.json --seed <seed> --train-words <n>`.
4. Tests: `pytest tests -q`.

Some research runners expect the original workspace layout, use absolute paths, or contain archival Git operations. The saved-results command above is the verified entry point for this standalone checkout. The original experiment suite took over 100 CPU-hours.

| Path | Contents |
| --- | --- |
| [paper/](paper/) | Compiled report, official NeurIPS style, LaTeX sources, and build instructions |
| [slides/](slides/) | Presentation PDF and the live results demo |
| [src/](src/) and [tests/](tests/) | Tokenizers, models, evaluation code, and tests |
| [results/](results/) | Generated reports and recorded experiment outputs |
| [data/](data/) and [rules/](rules/) | Data provenance, evaluation examples, and cited grammar rules |

## Credits

Mohamed Ismail Gasmi led the project, designed the grammar procedure, reviewed rules and data, and prepared the presentation. AI coding assistants contributed to the engineering: Claude Code (Anthropic) did experiment planning, code review, and the audit; Nova, a Gemini-based coding agent (Google), ran the experiments and wrote the first versions of most of the code in `src/`.

The project uses [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools), [PyTorch](https://pytorch.org/), and [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers). AraGPT2-base is included as a [reference comparison](results/09_reference_aragpt2.md). See the [paper bibliography](paper/references.bib) and [data provenance](data/LICENSES.md) for research and dataset credits.
