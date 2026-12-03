"""Regenerate every final results table and figure from the saved experiment outputs.

Reads only files under results/raw/ (copied from the experiment runs) and writes:
  results/*.md (tables), results/*.csv (same numbers), results/*.png (figures).
Run from the repo root:  python scripts/make_results.py
Needs only Python 3 + matplotlib. It does not retrain anything: training runs took
~100+ CPU-hours on the project's laptop (see README, "How to reproduce").
"""

import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results"
SEEDS = (101, 102, 103)


def load(rel):
    with open(RAW / rel, encoding="utf-8") as f:
        return json.load(f)


def ms(vals, nd=3):
    """mean ± sd (sample sd) over seeds."""
    return f"{st.mean(vals):.{nd}f} ± {st.stdev(vals):.{nd}f}" if len(vals) > 1 else f"{vals[0]:.{nd}f}"


def write_table(name, title, note, header, rows):
    md = [f"# {title}", "", note, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name)


def eval_b2_metrics(run_dir):
    s = load(f"{run_dir}/summary.json")
    e = load(f"{run_dir}/eval_b2.json")
    return {
        "words": s["words_seen"], "seed": s.get("seed"), "ram": s["peak_ram_mb"],
        "bpc": s["final_dev_bpc"],
        "unseen": e["unseen_group_i"]["unseen_bpw"],
        "pairs": e["rp_pairs_v2"]["overall_ab"]["accuracy_pct"],
        "struct": e["struct_pairs"]["overall"]["accuracy_pct"],
    }


# ---------------------------------------------------------------- 1. main 2x2 (Task 08)
def table_main_2x2():
    arms = [("bpe8k_flat", "BPE-8k, flat"), ("bpe8k_pooled", "BPE-8k, pooled"),
            ("rp_flat", "Root+pattern, flat"), ("rp_pooled", "Root+pattern, pooled")]
    rows, plot = [], []
    for arm, label in arms:
        S = [load(f"checkpoints/a5/{arm}_s{s}/summary.json") for s in SEEDS]
        P = [load(f"checkpoints/a5/{arm}_s{s}/rp_pairs_v2_eval.json") for s in SEEDS]
        P = [p[0] if isinstance(p, list) else p for p in P]
        bpc = [x["final_dev_bpc"] for x in S]
        rows.append([label, S[0]["total_params"], ms(bpc), ms([x["unseen_dev_bpw"] for x in S], 2),
                     ms([p["acc_overall"] for p in P], 2), sorted({x["words_seen"] for x in S})[0]])
        plot.append((label.replace(", ", "\n"), bpc, arm.startswith("rp")))
    write_table(
        "01_main_2x2_5M_words",
        "Main result: tokenizer × reading unit (5M training words, 3 seeds)",
        "Dev bits per character (lower is better), unseen-word bits per word in context (lower is better), "
        "root×pattern minimal pairs v2 accuracy (higher is better). Mean ± sd over seeds 101-103. "
        "Source: results/raw/checkpoints/a5/*/summary.json and rp_pairs_v2_eval.json.",
        ["Model", "Total params", "Dev bits/char", "Unseen words (bits/word)", "Minimal pairs (%)", "Training words"],
        rows)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    means = [st.mean(v) for _, v, _ in plot]
    err = [[st.mean(v) - min(v) for _, v, _ in plot], [max(v) - st.mean(v) for _, v, _ in plot]]
    bars = ax.bar([p[0] for p in plot], means, yerr=err, capsize=8,
                  color=["#2b6cb0" if rp else "#9aa5b1" for *_, rp in plot])
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.005, f"{m:.3f}", ha="center", fontsize=12)
    ax.set_ylim(2.10, 2.30)
    ax.set_ylabel("Dev bits per character (lower is better)")
    ax.set_title("5M words, 3 seeds (bars = min-max over seeds; y-axis starts at 2.10)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_main_2x2_dev_bpc.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2. clean data (Task 11)
def table_fixed_data():
    arms = [("bpe8k_flat_v2", "BPE-8k"), ("rp_flat_v2", "Root+pattern"),
            ("rp_flat_state", "Root+pattern + grammar state input"),
            ("rp_flat_aux", "Root+pattern + grammar labels as training target"),
            ("rp_flat_state_aux", "Root+pattern + both")]
    rows = []
    for arm, label in arms:
        M = [eval_b2_metrics(f"checkpoints/b2/{arm}_s{s}") for s in SEEDS]
        rows.append([label, ms([m["bpc"] for m in M]), ms([m["unseen"] for m in M], 2),
                     ms([m["pairs"] for m in M], 2), ms([m["struct"] for m in M], 2), M[0]["words"]])
    write_table(
        "02_clean_data_5M_words",
        "After the data fixes (punctuation split, sentence windows, tokenizers rebuilt): flat models, 5M words, 3 seeds",
        "Same metrics as table 01 plus structure pairs (ال agreement, gender agreement, preposition + verb). "
        "Unseen words here = 2,684 dev occurrences of new words whose root and pattern are known. "
        "Source: results/raw/checkpoints/b2/*/summary.json and eval_b2.json.",
        ["Model", "Dev bits/char", "Unseen words (bits/word)", "Minimal pairs (%)", "Structure pairs (%)", "Training words"],
        rows)


# ---------------------------------------------------------------- 3. 10M words
def table_scaling():
    dirs10 = {101: "q4", 102: "v4", 103: "u3"}
    out, fig_data = [], {}
    for arm, label in [("bpe8k_flat_v2", "BPE-8k"), ("rp_flat_v2", "Root+pattern")]:
        M5 = [eval_b2_metrics(f"checkpoints/b2/{arm}_s{s}") for s in SEEDS]
        M10 = [eval_b2_metrics(f"checkpoints/{dirs10[s]}/{arm}_10m_s{s}") for s in SEEDS]
        for name, M in (("5M", M5), ("10M", M10)):
            out.append([label, name, ms([m["bpc"] for m in M]), ms([m["unseen"] for m in M], 2),
                        ms([m["pairs"] for m in M], 2), ms([m["struct"] for m in M], 2), M[0]["words"]])
        fig_data[label] = ([m["bpc"] for m in M5], [m["bpc"] for m in M10])
    write_table(
        "03_scaling_5M_to_10M_words",
        "Doubling the training data (3 seeds each)",
        "Root+pattern stays ahead on every metric at 10M words; the gap narrows slightly "
        "(dev bits/char gap 0.088 → 0.077). Source: results/raw/checkpoints/{b2,q4,v4,u3}/.",
        ["Model", "Training words", "Dev bits/char", "Unseen words (bits/word)", "Minimal pairs (%)",
         "Structure pairs (%)", "Words seen"],
        out)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for label, color in (("BPE-8k", "#9aa5b1"), ("Root+pattern", "#2b6cb0")):
        v5, v10 = fig_data[label]
        ax.errorbar([5, 10], [st.mean(v5), st.mean(v10)], yerr=[st.stdev(v5), st.stdev(v10)],
                    marker="o", capsize=6, label=label, color=color)
    ax.set_xticks([5, 10])
    ax.set_xlabel("Training words (millions)")
    ax.set_ylabel("Dev bits per character (lower is better)")
    ax.set_title("Data scaling, 3 seeds (error bars = sd)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_scaling_dev_bpc.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. tokenizers
def table_tokenizers():
    t = load("b0_tokenizers_v3_comparison.json")["tokenizers"]
    rows = [[k, v["vocab_size"], v["tokens_per_word"], v["fallback_rate_pct"], v["roundtrip_pct"]]
            for k, v in t.items() if k in ("bpe8k_v3", "rp_v3")]
    d = load("tokenizers_dev.json")
    integ = {r["tokenizer"]: r["root_integrity_pct"] for r in d["dev_wiki"]}
    write_table(
        "04_tokenizers",
        "Tokenizers used in the final models (200k dev words)",
        "Fallback = share of words the root+pattern tokenizer can't analyze (names, loanwords) and splits "
        "with a small BPE instead. Root integrity (earlier tokenizer study, dev_wiki): share of words with a "
        f"real root whose root letters stay in one token: BPE-8k {integ.get('Plain BPE 8k')}%, "
        f"root+pattern {integ.get('RP v2')}%. Sources: results/raw/b0_tokenizers_v3_comparison.json, "
        "results/raw/tokenizers_dev.json.",
        ["Tokenizer", "Vocabulary", "Tokens per word", "Fallback (%)", "Round trip (%)"],
        rows)


# ---------------------------------------------------------------- 5. grammar rules on held-out data
def table_rules():
    s = load("s7_ud_test_eval.json")
    h = load("structure_search/heldout4_metrics.json")
    rows = [
        ["Rules: genitive (حروف الجر, إضافة, نعت)", "PADT test (680 sent.)", "gold word features",
         s["setting_G"]["coverage_X_pct"], s["setting_G"]["accuracy_Y_pct"], "–", "–", "–"],
        ["Rules: genitive (حروف الجر, إضافة, نعت)", "PADT test (680 sent.)", "CAMeL (plain text)",
         s["setting_C"]["coverage_X_pct"], s["setting_C"]["accuracy_Y_pct"], "–", "–", "–"],
    ]
    for key, label in (("tier_85pct", "Sentence reader, high-precision rules only"),
                       ("combined_repaired", "Sentence reader, all three cases")):
        for setting, sname in (("setting_g", "gold word features"), ("setting_c", "CAMeL (plain text)")):
            r = h[setting][key]
            nom, acc = (r["nom_acc"], r["acc_acc"]) if key != "tier_85pct" else ("–", "–")
            rows.append([label, "held-out 1,000 sent.", sname, r["coverage_pct"], r["accuracy_pct"],
                         nom, acc, r["gen_acc"]])
    write_table(
        "05_grammar_rules_case_endings",
        "Rule-based case assignment from Arabic grammar (no learning), on held-out treebank sentences",
        "Coverage = share of case-bearing words the rules decide; accuracy on those. Nominative / accusative / "
        "genitive accuracy where available (0 = that rule set decides no word of that case). "
        "Sources: results/raw/s7_ud_test_eval.json, results/raw/structure_search/heldout4_metrics.json.",
        ["System", "Data", "Word analysis", "Coverage (%)", "Accuracy (%)", "Nom acc (%)", "Acc acc (%)", "Gen acc (%)"],
        rows)


# ---------------------------------------------------------------- 6. diacritizer
def table_diacritizer():
    full = load("generate/full_diacritizer_val_eval.json")["rows"]
    seeds = [load(f"checkpoints/d1/char_diacritizer_s{s}/eval_val.json") for s in SEEDS]
    fix = load("generate/grammar_fix_fadel_val_eval.json")["rows"]
    k1, k2 = "with_case_exc_no_diac", "without_case_exc_no_diac"
    rows = [
        ["CAMeL analyzer (its own endings)", full["row_a_camel_diac"]["der"][k1], full["row_a_camel_diac"]["der"][k2], 1],
        ["CAMeL stems + our grammar-rule endings", full["row_b_hybrid_all"]["der"][k1], full["row_b_hybrid_all"]["der"][k2], 1],
        ["Trained character model (BiLSTM)", ms([x["der"][k1] for x in seeds], 2), ms([x["der"][k2] for x in seeds], 2), 3],
        ["Trained model, endings overwritten by high-precision rules", fix["row_4_rules_high_prec"]["der"][k1],
         fix["row_4_rules_high_prec"]["der"][k2], 1],
    ]
    write_table(
        "06_diacritizer",
        "Restoring diacritics (تشكيل) on the Fadel et al. Tashkeela benchmark, validation set",
        "Diacritic error rate (DER, %, lower is better), excluding characters with no diacritic, with and without "
        "the final (case) ending. The trained model was trained only on the benchmark's own training split. "
        "Published systems report numbers on the test split, which this project has not opened, so they are "
        "not listed here. Sources: results/raw/generate/full_diacritizer_val_eval.json, "
        "results/raw/checkpoints/d1/*/eval_val.json, results/raw/generate/grammar_fix_fadel_val_eval.json.",
        ["System", "DER with case ending", "DER without case ending", "Seeds"],
        rows)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    labels = ["CAMeL", "CAMeL +\nrule endings", "Trained\nmodel", "Trained +\nrule override"]
    vals = [rows[0][1], rows[1][1], st.mean([x["der"][k1] for x in seeds]), rows[3][1]]
    bars = ax.bar(labels, vals, color=["#9aa5b1", "#9aa5b1", "#2b6cb0", "#c05621"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", fontsize=11)
    ax.set_ylabel("DER with case ending (%, lower is better)")
    ax.set_title("Diacritization error, Fadel val")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_diacritizer_der.png")
    plt.close(fig)


# ---------------------------------------------------------------- 7. role tagger, word analyzer
def table_tagger_and_analyzer():
    t = load("tagger/t3_evaluation.json")["systems"]
    rows = []
    for key, label in (("a_rule_reader", "Rule reader"), ("c_trained_tagger", "Trained tagger (with rule hints)"),
                       ("d_ablation_no_reader", "Trained tagger (no rule hints)")):
        if key not in t:
            key = next((k for k in t if k.startswith(key[:1] + "_")), key)
        s = t[key]
        rows.append([label, s["overall_role_accuracy_pct"], s["overall_case_accuracy_pct"],
                     s["per_role"]["فاعل"]["accuracy_pct"], s["per_role"]["مفعول به"]["accuracy_pct"]])
    write_table(
        "07_role_tagger",
        "Finding grammatical roles on plain text (PADT dev, CAMeL word analysis), seed 101 only",
        "Role = فعل/فاعل/مفعول به/مبتدأ/خبر/مجرور/مضاف إليه/نعت/... per word; case = nom/acc/gen/none. "
        "Single seed; preliminary. Source: results/raw/tagger/t3_evaluation.json.",
        ["System", "Role accuracy (%)", "Case accuracy (%)", "Subject (فاعل) (%)", "Object (مفعول به) (%)"],
        rows)
    w = load("word_analyzer/eval_test.json")
    rows = [
        ["Held-out word types (never seen in training)", w["test_overall"]["total_words"],
         round(w["test_overall"]["root_exact_acc"], 2), round(w["test_overall"]["pattern_acc"], 2), "–"],
        ["  of which: stem never seen in training", w["test_subsets"]["unseen_stem"]["total"],
         round(w["test_subsets"]["unseen_stem"]["root_exact_acc"], 2),
         round(w["test_subsets"]["unseen_stem"]["pattern_acc"], 2), "–"],
        ["Quranic Arabic Corpus gold roots", w["qac_gold_benchmark"]["all"]["total"],
         round(w["qac_gold_benchmark"]["all"]["model_acc"], 2), "–",
         round(w["qac_gold_benchmark"]["all"]["camel_acc"], 2)],
    ]
    write_table(
        "08_word_analyzer",
        "Our small trained word analyzer (word → root, pattern), one word at a time, no context",
        "Accuracy against CAMeL's labels on held-out word types, and against hand-checked Quranic roots "
        "(CAMeL's own accuracy alongside). Source: results/raw/word_analyzer/eval_test.json.",
        ["Test set", "Words", "Root exact (%)", "Pattern (%)", "CAMeL root (%)"],
        rows)


# ---------------------------------------------------------------- 8. reference
def table_reference():
    a = load("b3_aragpt2_dev_bpc.json")
    b = load("b3_aragpt2_dev_bpc_v2.json")
    rows = [["AraGPT2-base (published, 135M params)", "Task 08 dev windows", a["dev_wiki_bpc_eval"]["dev_bpc"]],
            ["AraGPT2-base (published, 135M params)", "Task 11 sentence windows", b["dev_wiki_bpc_eval"]["dev_bpc"]]]
    write_table(
        "09_reference_aragpt2",
        "Reference point: a published Arabic model on the same dev text",
        "Not a fair comparison: AraGPT2 has ~65× more parameters, saw ~8.5B training tokens, and was trained on "
        "Arabic Wikipedia, which may include this dev text. Our best models: 2.189 (table 01), 2.014 (table 02). "
        "Sources: results/raw/b3_aragpt2_dev_bpc.json, b3_aragpt2_dev_bpc_v2.json.",
        ["Model", "Text", "Dev bits/char"],
        rows)


if __name__ == "__main__":
    for fn in (table_main_2x2, table_fixed_data, table_scaling, table_tokenizers, table_rules,
               table_diacritizer, table_tagger_and_analyzer, table_reference):
        fn()
