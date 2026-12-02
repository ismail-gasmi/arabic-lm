# Corpus Licenses and Data Provenance

This document records the provenance, licensing terms, and permissible usage for all datasets used in `projects/arabic-lm`. All raw corpora, intermediate text files, and splits reside under `projects/arabic-lm/data/` and are excluded from Git version control.

---

## 1. Tashkeela: Arabic Vocalized Text Corpus

- **Name:** Tashkeela: Arabic vocalized text Corpus
- **Author:** Dr. Taha Zerrouki, Azzeddine Balla
- **URL:** [SourceForge](http://tashkeela.sourceforge.net) | [GitHub](https://github.com/linuxscout/tashkeela)
- **Reference:** T. Zerrouki, A. Balla, *Tashkeela: Novel corpus of Arabic vocalized texts, data for auto-diacritization systems*, Data in Brief, Feb 2017. DOI: `10.1016/j.dib.2017.01.011`.
- **Version / Date:** Version 0.3 (UTF-8), released 2017.
- **License:** GNU General Public License v2 (GPL-2.0).
- **Permissible Usage:** Free for research, linguistic analysis, corpus creation, and derivation under the terms of GPLv2.

---

## 2. Arabic Wikipedia

- **Name:** Arabic Wikipedia Corpus (`amitness/wikipedia_ar`)
- **Curator / Host:** Amit Chaudhary (`amitness`) on Hugging Face / Wikimedia Foundation
- **URL:** [Hugging Face](https://huggingface.co/datasets/amitness/wikipedia_ar) | [Arabic Wikipedia](https://ar.wikipedia.org)
- **Version / Date:** Snapshot from April 2023 (uploaded April 26 – May 16, 2023). 1,203,217 articles across 7 Parquet shards.
- **License:** Creative Commons Attribution-ShareAlike 3.0 / 4.0 Unported (CC BY-SA 3.0 / 4.0) and GNU Free Documentation License (GFDL).
- **Permissible Usage:** Free redistribution, commercial/non-commercial reuse, transformation, and adaptation with attribution and share-alike licensing.

---

## 3. Digitized School Textbooks

- **Name:** ~14 Arabic Reading and Grammar School Textbooks
- **Issuing Bodies:** Respective National Ministries of Education (pending confirmation from Ismail).
- **Version / Date:** Grades and curriculum years pending Ismail's input.
- **License:** © Issuing Ministry of Education.
- **Permissible Usage:** Private academic research and local model training only. Raw text and scanned pages are strictly NOT redistributed or committed to repository branches.

---

## 4. Quranic Arabic Corpus (Morphological Gold Reference)

- **Name:** The Quranic Arabic Corpus: Morphology File v0.4
- **Curator:** Kais Dukes, Language Research Group, University of Leeds
- **URL:** [Quranic Arabic Corpus](http://corpus.quran.com)
- **Version / Date:** Version 0.4 (2011).
- **License:** GNU General Public License v3 (GPL-3.0).
- **Permissible Usage:** Free for non-commercial linguistic research, analysis, and derivation under GPLv3.

---

## 5. Universal Dependencies: Arabic-PADT (Prague Arabic Dependency Treebank)

- **Name:** UD_Arabic-PADT
- **Curators / Contributors:** Dima Taji, Nizar Habash, Daniel Zeman, et al. / Universal Dependencies Consortium
- **URL:** [GitHub](https://github.com/UniversalDependencies/UD_Arabic-PADT) | [Universal Dependencies](https://universaldependencies.org/treebanks/ar_padt/index.html)
- **Version / Release Tag:** `r2.19` (commit `53a6ea943f54376bd45f6116fb03ab6c405cc70b`)
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0).
- **Permissible Usage:** Non-commercial academic research, linguistic parsing evaluation, grammatical structure analysis, and derivative benchmarks with attribution and share-alike terms.
- **Data Extent:** 7,664 sentences (6,075 train, 909 dev, 680 test); 282,442 syntactic words, 38,333 multiword tokens.

---

## 6. Fadel et al. Diacritization Benchmark (Arabic Text Diacritization)

- **Name:** Arabic Text Diacritization Benchmark
- **Authors:** Ali Fadel, Ibraheem Tuffaha, Bara' Al-Jawarneh, Mahmoud Al-Ayyoub
- **Reference:** A. Fadel et al., *Arabic Text Diacritization Using Deep Neural Networks*, Computer Speech & Language, 2019 / arXiv:1905.01965.
- **URL:** [GitHub](https://github.com/AliOsm/arabic-text-diacritization)
- **Version / Commit:** commit `e08357917e3f8fe439167c1e33d26a27e7ca94f5`
- **License:** MIT License (codebase/benchmark); underlying text is derived from Tashkeela (GPL-2.0).
- **Permissible Usage:** Open research benchmark for vocalization, harakat restoration, and case ending evaluation.
- **Data Extent:** 55,000 sentences (50,000 train, 2,500 val, 2,500 test); 2,703,169 words.

