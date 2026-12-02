import json

with open("projects/arabic-lm/results/h1_letter_meaning.json") as f:
    res = json.load(f)

print("=== 1. TAG ENRICHMENT ===")
for r in res["tag_enrichment"]:
    t = r["target"]
    tg = r["tag"]
    tp = r["target_pct"]
    tw = r["target_with_tag"]
    tc = r["target_count"]
    cp = r["cohort_pct"]
    cw = r["cohort_with_tag"]
    cc = r["cohort_count"]
    odds = r["or_vs_cohort"]
    p = r["p_vs_cohort"]
    ph = r["p_cohort_holm"]
    print(f"{t:10s} -> {tg:15s}: Target {tp:4.1f}% ({tw:2d}/{tc:3d}) vs Cohort {cp:4.1f}% ({cw:2d}/{cc:4d}) | OR={odds:.2f}, p={p:.4f}, p_holm={ph:.4f}")

print("\n=== 2. WORD2VEC EMBEDDING TESTS ===")
for r in res["w2v_embedding_tests"]:
    t = r["target"]
    pos = r["position"]
    cnt = r["count"]
    obs = r["observed_sim"]
    ocp_m = r["ocp_null_mean"]
    ocp_d = r["ocp_effect_d"]
    ocp_p = r["ocp_p_value"]
    ocp_ph = r["ocp_p_holm"]
    rand_m = r["rand_null_mean"]
    rand_d = r["rand_effect_d"]
    rand_p = r["rand_p_value"]
    print(f"{t:10s} @ {pos:4s} (N={cnt:3d}) | Obs: {obs:.4f} | OCP Null: {ocp_m:.4f} (d={ocp_d:+.2f}, p={ocp_p:.4f}, p_holm={ocp_ph:.4f}) | Rand Null: {rand_m:.4f} (d={rand_d:+.2f}, p={rand_p:.4f})")

print("\n=== 3. LEARNED LM EMBEDDING TESTS ===")
for r in res["learned_embedding_tests"]:
    t = r["target"]
    pos = r["position"]
    cnt = r["count"]
    obs = r["observed_sim"]
    ocp_m = r["ocp_null_mean"]
    ocp_d = r["ocp_effect_d"]
    ocp_p = r["ocp_p_value"]
    ocp_ph = r["ocp_p_holm"]
    rand_m = r["rand_null_mean"]
    rand_d = r["rand_effect_d"]
    rand_p = r["rand_p_value"]
    print(f"{t:10s} @ {pos:4s} (N={cnt:3d}) | Obs: {obs:.4f} | OCP Null: {ocp_m:.4f} (d={ocp_d:+.2f}, p={ocp_p:.4f}, p_holm={ocp_ph:.4f}) | Rand Null: {rand_m:.4f} (d={rand_d:+.2f}, p={rand_p:.4f})")

print("\n=== 4. MINIMAL PAIRS ===")
for r in res["minimal_pairs"]:
    p = r["pair"]
    sim = r["cosine_similarity"]
    sim_str = f"{sim:.4f}" if sim is not None else "N/A"
    base = r["baseline_sim"]
    delta = r["delta_over_baseline"]
    delta_str = f"{delta:+.4f}" if delta is not None else "N/A"
    desc = r["description"]
    print(f"{p:15s} | cos_sim: {sim_str} (base {base:.4f}, delta: {delta_str}) | {desc}")
