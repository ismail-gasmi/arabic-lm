import json

with open("projects/arabic-lm/results/h2_h3_submorphemes.json") as f:
    data = json.load(f)

print("=========================================")
print("=== H2: PERMUTATION FAMILIES (WORD2VEC) ===")
print("=========================================")
h2_w = data["h2_permutations_w2v"]
print(f"Number of families: {h2_w['n_families']}, Number of pairs: {h2_w['n_pairs']}")
print(f"Observed Mean Sim: {h2_w['observed_mean_sim']:.5f} (std: {h2_w['observed_std_sim']:.4f})")
print(f"OCP Null Mean:     {h2_w['ocp_null_mean']:.5f} (d={h2_w['ocp_effect_d']:+.2f}, p={h2_w['ocp_p_value']:.4f})")
print(f"Random Null Mean:  {h2_w['rand_null_mean']:.5f} (d={h2_w['rand_effect_d']:+.2f}, p={h2_w['rand_p_value']:.4f})")
print(f"In-place 2-of-3:   {h2_w['inplace_2of3_mean']:.5f}")

print("\nTop 10 Permutation Families (Word2Vec):")
for i, fam in enumerate(h2_w["top_10_families"], 1):
    chars = "-".join(fam["characters"])
    roots = ", ".join(fam["roots"])
    sim = fam["mean_sim"]
    print(f"  {i}. [{chars}] (sim: {sim:.4f}): roots={roots}")
    for r, gs in fam["glosses"].items():
        print(f"      {r}: {gs}")

print("\n=========================================")
print("=== H2: PERMUTATION FAMILIES (LEARNED LM) ===")
print("=========================================")
h2_l = data["h2_permutations_learned"]
print(f"Observed Mean Sim: {h2_l['observed_mean_sim']:.5f} (std: {h2_l['observed_std_sim']:.4f})")
print(f"OCP Null Mean:     {h2_l['ocp_null_mean']:.5f} (d={h2_l['ocp_effect_d']:+.2f}, p={h2_l['ocp_p_value']:.4f})")
print(f"Random Null Mean:  {h2_l['rand_null_mean']:.5f} (d={h2_l['rand_effect_d']:+.2f}, p={h2_l['rand_p_value']:.4f})")
print(f"In-place 2-of-3:   {h2_l['inplace_2of3_mean']:.5f}")

print("\n=========================================")
print("=== H3: TWO-LETTER NUCLEI (WORD2VEC) ====")
print("=========================================")
h3_w = data["h3_nuclei_w2v"]
for n_type in ["C1_C2", "C2_C3", "C1_C3"]:
    res = h3_w[n_type]
    print(f"[{n_type:5s}] N_nuclei={res['n_nuclei']:3d}, N_pairs={res['n_pairs']:4d} | Obs: {res['observed_mean_sim']:.5f} vs Null: {res['null_mean']:.5f} (d={res['effect_d']:+.2f}, p={res['p_value']:.4f})")

print("\nTop 10 C1-C2 Nuclei (Word2Vec):")
for i, nuc in enumerate(h3_w["C1_C2"]["top_10_nuclei"], 1):
    n_str = nuc["nucleus"]
    roots = ", ".join(nuc["roots"])
    sim = nuc["mean_sim"]
    print(f"  {i}. [{n_str}] (sim: {sim:.4f}, N={nuc['count']}): {roots}")
    for r, gs in nuc["glosses"].items():
        print(f"      {r}: {gs}")

print("\n=========================================")
print("=== H3: TWO-LETTER NUCLEI (LEARNED LM) ==")
print("=========================================")
h3_l = data["h3_nuclei_learned"]
for n_type in ["C1_C2", "C2_C3", "C1_C3"]:
    res = h3_l[n_type]
    print(f"[{n_type:5s}] N_nuclei={res['n_nuclei']:3d}, N_pairs={res['n_pairs']:4d} | Obs: {res['observed_mean_sim']:.5f} vs Null: {res['null_mean']:.5f} (d={res['effect_d']:+.2f}, p={res['p_value']:.4f})")
