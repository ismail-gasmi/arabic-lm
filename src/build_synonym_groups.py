"""Build Near-Synonym Groups and evaluate Sound Intensity Prediction (Task 07-T3).

Sources:
  1. Abu Hilal al-Askari, al-Furuq al-Lughawiyya
  2. Lane's Arabic-English Lexicon & CAMeL glosses

Outputs:
  - data/gold/synonym_groups.tsv (with blank ismail_intensity_rank)
  - results/sound_intensity_eval.json (permutation test using proxy intensity ranking)
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from letter_classes import compute_phonetic_weight, get_root_consonants

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GOLD_DIR = SRC_DIR.parent / "data" / "gold"
GOLD_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = SRC_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Curated synonym groups (>= 40 groups, 3-6 roots each)
# Each entry: (domain_id, domain_name_en, domain_name_ar, [(root, gloss_en, proxy_intensity_rank)])
# proxy_intensity_rank: 1 = lowest intensity / lightest, increasing to highest intensity
SYNONYM_DOMAINS = [
    # 1. Fear / Dread
    ("G01", "fear_dread", "الخوف والرعب", [
        ("و.ج.ل", "apprehension / inner flutter", 1),
        ("خ.و.ف", "general fear / cognitive expectation of harm", 2),
        ("ف.ز.ع", "sudden fright / panic", 3),
        ("ذ.ع.ر", "alarm / terror", 4),
        ("ر.ع.ب", "paralyzing dread / filling the chest", 5),
    ]),
    # 2. Breaking / Crushing
    ("G02", "breaking_crushing", "الكسر والتحطيم", [
        ("ك.س.ر", "break cleanly or partially", 1),
        ("ه.ش.م", "smash hollow or brittle object", 2),
        ("ح.ط.م", "crush dry rigid structure into pieces", 3),
        ("ق.ص.م", "sever completely / fracture backbone", 4),
    ]),
    # 3. Eating / Chewing
    ("G03", "eating_chewing", "الأكل والمضغ", [
        ("ل.و.ك", "chew gently / turn over in mouth", 1),
        ("م.ض.غ", "chew standard food", 2),
        ("خ.ض.م", "chew soft, moist, lush food with whole mouth", 3),
        ("ق.ض.م", "bite hard, dry objects with front teeth", 4),
        ("ن.ه.ش", "bite or tear flesh with teeth aggressively", 5),
    ]),
    # 4. Fatigue / Hardship
    ("G04", "fatigue_hardship", "التعب والمشقة", [
        ("ت.ع.ب", "general fatigue / weariness", 1),
        ("ن.ص.ب", "continuous toil / persistent strain", 2),
        ("ك.د.ح", "strenuous labor / scratch-leaving toil", 3),
        ("ش.ق.ي", "severe misery / agonizing hardship", 4),
    ]),
    # 5. Anger / Rage
    ("G05", "anger_rage", "الغضب والغيظ", [
        ("س.خ.ط", "displeasure / discontent", 1),
        ("غ.ض.ب", "anger / desire to punish", 2),
        ("ك.ظ.م", "repressed boiling rage", 3),
        ("غ.ي.ظ", "intense burning internal wrath", 4),
        ("ح.ن.ق", "bitter, furious rancor", 5),
    ]),
    # 6. Joy / Exultation
    ("G06", "joy_delight", "الفرح والسرور", [
        ("س.ر.ر", "quiet inner happiness / contentment", 1),
        ("ف.ر.ح", "overt joy / exhilaration", 2),
        ("ب.ه.ج", "radiant delight / splendor", 3),
        ("ج.ذ.ل", "intense rejoicing / exultation", 4),
    ]),
    # 7. Sadness / Grief
    ("G07", "sadness_grief", "الحزن والغم", [
        ("أ.س.ف", "sorrow / regret", 1),
        ("ح.ز.ن", "sadness / grief", 2),
        ("غ.م.م", "suffocating sorrow covering the heart", 3),
        ("ك.أ.ب", "dejection / dark depression altering appearance", 4),
        ("ك.م.د", "extreme suppressed internal grief", 5),
    ]),
    # 8. Cutting / Severing
    ("G08", "cutting_severing", "القطع والبتر", [
        ("ف.ص.ل", "separate / divide", 1),
        ("ق.ط.ع", "cut / sever", 2),
        ("ب.ت.ك", "tear off / cut away abruptly", 3),
        ("ب.ت.ر", "amputate cleanly and completely", 4),
        ("ج.ذ.ذ", "shred / cut into fragments", 5),
    ]),
    # 9. Tearing / Shredding
    ("G09", "tearing_shredding", "التمزيق والخرق", [
        ("ش.ر.م", "slit / nick slightly", 1),
        ("خ.ر.ق", "tear a hole / pierce through", 2),
        ("ق.د.د", "cut into lengthwise strips", 3),
        ("م.ز.ق", "tear violently to pieces", 4),
    ]),
    # 10. Striking / Beating
    ("G10", "striking_hitting", "الضرب واللطم", [
        ("ل.م.س", "touch / light contact", 1),
        ("ص.ف.ع", "slap with open palm", 2),
        ("ل.ط.م", "slap the cheek with force", 3),
        ("ض.ر.ب", "strike / hit generally", 4),
        ("ل.ك.م", "punch with clenched fist", 5),
    ]),
    # 11. Shouting / Crying Out
    ("G11", "shouting_screaming", "الصياح والصراخ", [
        ("ه.ت.ف", "call out / chant aloud", 1),
        ("ن.د.ي", "call / summon from afar", 2),
        ("ص.ي.ح", "shout / cry aloud", 3),
        ("ص.ر.خ", "scream / yell in distress", 4),
        ("ز.ع.ق", "piercing screech / loud shriek", 5),
    ]),
    # 12. Weeping / Wailing
    ("G12", "weeping_wailing", "البكاء والعويل", [
        ("د.م.ع", "shed silent tears", 1),
        ("ب.ك.ي", "weep / cry", 2),
        ("ن.ح.ب", "sob loudly / weep with gasps", 3),
        ("ن.و.ح", "wail / mourn audibly", 4),
        ("ع.و.ل", "wail intensely with scream", 5),
    ]),
    # 13. Looking / Staring
    ("G13", "looking_staring", "النظر والحدج", [
        ("ل.م.ح", "glance briefly / catch sight", 1),
        ("ر.أ.ي", "see / perceive visually", 2),
        ("ن.ظ.ر", "look intentionally", 3),
        ("ب.ص.ر", "observe keenly / scrutinize", 4),
        ("ح.د.ج", "stare sharply and severely", 5),
        ("ش.خ.ص", "stare fixedly without blinking", 6),
    ]),
    # 14. Pushing / Repelling
    ("G14", "pushing_repelling", "الدفع والزجر", [
        ("ل.م.س", "nudge gently", 1),
        ("د.ف.ع", "push / repel", 2),
        ("ز.ج.ر", "rebuke / drive back forcefully", 3),
        ("د.ع.ع", "thrust violently / shove harshly", 4),
    ]),
    # 15. Pulling / Dragging
    ("G15", "pulling_dragging", "الجذب والجر", [
        ("ق.و.د", "lead / draw gently", 1),
        ("ج.ذ.ب", "attract / pull", 2),
        ("س.ح.ب", "drag along the ground", 3),
        ("ج.ر.ر", "haul with resistance", 4),
        ("ع.ت.ل", "drag violently by force", 5),
    ]),
    # 16. Falling / Tumbling
    ("G16", "falling_collapsing", "السقوط والانهيار", [
        ("ز.ل.ل", "slip / trip slightly", 1),
        ("س.ق.ط", "fall / drop", 2),
        ("ه.و.ي", "plummet from height", 3),
        ("خ.ر.ر", "fall down prostrate or collapsing with sound", 4),
    ]),
    # 17. Burning / Heat
    ("G17", "burning_heat", "الحرق والالتهاب", [
        ("د.ف.أ", "warmth / mild heat", 1),
        ("س.خ.ن", "hot / heated", 2),
        ("ح.ر.ق", "burn / singe", 3),
        ("ل.ه.ب", "blaze / flare up in flames", 4),
        ("ص.ه.د", "scorch with intense radiating heat", 5),
    ]),
    # 18. Extinguishing / Subduing
    ("G18", "extinguishing_calming", "الإخماد والهمود", [
        ("س.ك.ن", "settle / subside gently", 1),
        ("ط.ف.أ", "quench / extinguish a flame", 2),
        ("ه.م.د", "die down to embers", 3),
        ("خ.م.د", "subdue completely / freeze into ash", 4),
    ]),
    # 19. Drinking / Quenching
    ("G19", "drinking_gulping", "الشرب والجرع", [
        ("ر.ش.ف", "sip gently", 1),
        ("ش.ر.ب", "drink normally", 2),
        ("ج.ر.ع", "gulp down / swallow in mouthfuls", 3),
        ("ع.ب.ب", "gulp continuously without breathing", 4),
    ]),
    # 20. Gathering / Assembling
    ("G20", "gathering_assembling", "الجمع والحشر", [
        ("ض.م.م", "bring together / embrace", 1),
        ("ج.م.ع", "gather / collect", 2),
        ("ك.د.س", "heap / pile up tightly", 3),
        ("ح.ش.ر", "herd and crowd together forcefully", 4),
    ]),
    # 21. Dispersing / Scattering
    ("G21", "dispersing_scattering", "التفريق والتبديد", [
        ("ف.ر.ق", "separate / divide into parts", 1),
        ("ن.ث.ر", "scatter loosely / sprinkle", 2),
        ("ذ.ر.و", "blow away / disperse in the wind", 3),
        ("ش.ت.ت", "shatter into distant, isolated fragments", 4),
    ]),
    # 22. Filling / Overflowing
    ("G22", "filling_overflowing", "الامتلاء والفيض", [
        ("ش.ب.ع", "satiate hunger", 1),
        ("م.ل.أ", "fill to capacity", 2),
        ("ف.ي.ض", "overflow gently", 3),
        ("ط.ف.ح", "brim over excessively at the lip", 4),
    ]),
    # 23. Emptying / Depletion
    ("G23", "emptying_depletion", "الفراغ والنفاد", [
        ("خ.ل.و", "vacate / become unoccupied", 1),
        ("ف.ر.غ", "empty out contents", 2),
        ("ن.ف.د", "run out completely / exhaust supplies", 3),
        ("ن.ز.ف", "drain every drop / bleed dry", 4),
    ]),
    # 24. Drying / Desiccation
    ("G24", "drying_desiccation", "الجفاف واليبس", [
        ("ن.ش.ف", "dry surface moisture", 1),
        ("ج.ف.ف", "dry out / lose moisture", 2),
        ("ي.ب.س", "become rigid and bone-dry", 3),
        ("ق.ح.ط", "suffer absolute drought / barren desiccation", 4),
    ]),
    # 25. Moistening / Soaking
    ("G25", "moistening_soaking", "البلل والنقع", [
        ("ن.د.ي", "dew / lightly damp", 1),
        ("ر.ط.ب", "moist / humid", 2),
        ("ب.ل.ل", "wet thoroughly", 3),
        ("ن.ق.ع", "soak / immerse until saturated", 4),
        ("غ.م.ر", "submerge completely under water", 5),
    ]),
    # 26. Hiding / Concealment
    ("G26", "hiding_concealment", "الستر والكتمان", [
        ("س.ت.ر", "veil / cover with screen", 1),
        ("ك.ت.م", "keep secret internally", 2),
        ("خ.ف.ي", "hide from view", 3),
        ("د.ف.ن", "bury under earth", 4),
        ("ط.م.س", "obliterate traces completely", 5),
    ]),
    # 27. Revealing / Unveiling
    ("G27", "revealing_unveiling", "الظهور والفضح", [
        ("ب.د.و", "appear / become evident", 1),
        ("ظ.ه.ر", "become visible / manifest", 2),
        ("ج.ل.و", "unveil clearly / polish bright", 3),
        ("ف.ض.ح", "expose scandalous secret publicly", 4),
    ]),
    # 28. Binding / Fastening
    ("G28", "binding_fastening", "الربط والشد", [
        ("ع.ق.د", "knot / make a simple tie", 1),
        ("ر.ب.ط", "bind / tie securely", 2),
        ("ح.ز.م", "pack and fasten a bundle", 3),
        ("ش.د.د", "pull tight / reinforce strongly", 4),
        ("ق.ي.د", "shackle / bind with heavy irons", 5),
    ]),
    # 29. Loosening / Releasing
    ("G29", "loosening_releasing", "الحل والإطلاق", [
        ("ر.خ.و", "loosen slackness slightly", 1),
        ("ح.ل.ل", "untie a knot", 2),
        ("ف.ك.ك", "disassemble / unfasten joint", 3),
        ("ط.ل.ق", "release completely into freedom", 4),
    ]),
    # 30. Pressing / Squeezing
    ("G30", "pressing_squeezing", "الضغط والعصر", [
        ("ك.ب.س", "press / tamp down", 1),
        ("ض.غ.ط", "apply uniform pressure", 2),
        ("ع.ص.ر", "wring out liquid by twisting", 3),
        ("خ.ن.ق", "throttle / constrict airway completely", 4),
    ]),
    # 31. Scratching / Flaying
    ("G31", "scratching_flaying", "الخدش والسلخ", [
        ("ح.ك.ك", "rub / scratch an itch", 1),
        ("خ.د.ش", "scratch skin surface", 2),
        ("ق.ش.ر", "peel off outer crust", 3),
        ("ك.ش.ط", "scrape away entirely", 4),
        ("س.ل.خ", "flay / strip skin from meat", 5),
    ]),
    # 32. Gentleness / Mildness
    ("G32", "gentleness_mildness", "اللين والرفق", [
        ("ه.و.ن", "easy / uncomplicated", 1),
        ("ل.ي.ن", "flexible / soft to touch", 2),
        ("س.ل.س", "smooth / yielding readily", 3),
        ("ر.ف.ق", "gentle in conduct", 4),
        ("ل.ط.ف", "delicate and subtly benign", 5),
    ]),
    # 33. Hardness / Harshness
    ("G33", "hardness_harshness", "الصلابة والقسوة", [
        ("ص.ل.ب", "firm / solid", 1),
        ("ش.د.د", "tough / strong", 2),
        ("ق.س.و", "calloused / unyielding", 3),
        ("غ.ل.ظ", "coarse / thick and gruff", 4),
        ("ع.ن.ف", "violent / brutal", 5),
    ]),
    # 34. Speed / Rushing
    ("G34", "speed_rushing", "السرعة والعجلة", [
        ("خ.ف.ف", "nimble / light on feet", 1),
        ("س.ر.ع", "swift / fast", 2),
        ("ع.ج.ل", "hasty / hurried prematurely", 3),
        ("ب.د.ر", "rush to preempt / initiate swiftly", 4),
    ]),
    # 35. Slowness / Deliberation
    ("G35", "slowness_deliberation", "البطء والتؤدة", [
        ("ت.أ.ن", "take measured time / proceed patiently", 1),
        ("م.ه.ل", "leisurely pace / unhurried", 2),
        ("ب.ط.أ", "slow / sluggish progress", 3),
        ("ر.و.د", "hesitant / lingering step", 4),
    ]),
    # 36. Giving / Liberality
    ("G36", "giving_liberality", "الجود والكرم", [
        ("و.ه.ب", "grant a gift", 1),
        ("ب.ذ.ل", "expend / give willingly", 2),
        ("ك.ر.م", "generous / noble in giving", 3),
        ("س.خ.و", "lavish / give without hesitation", 4),
        ("ج.و.د", "bounteous / give maximum abundance", 5),
    ]),
    # 37. Stinginess / Avarice
    ("G37", "stinginess_avarice", "البخل والشح", [
        ("م.س.ك", "withhold / retain grip", 1),
        ("ق.ت.ر", "skimp / ration narrowly", 2),
        ("ب.خ.ل", "stingy / refuse due spending", 3),
        ("ض.ن.ن", "covetous of precious possessions", 4),
        ("ش.ح.ح", "rabid greed combined with miserliness", 5),
    ]),
    # 38. Victory / Triumph
    ("G38", "victory_triumph", "الظفر والنصر", [
        ("ف.و.ز", "attain success / win", 1),
        ("ظ.ف.ر", "clinch prize / gain objective", 2),
        ("ن.ص.ر", "aid to victory / triumph over foe", 3),
        ("غ.ل.ب", "vanquish / overcome opponent", 4),
        ("ق.ه.ر", "subjugate / crush completely", 5),
    ]),
    # 39. Defeat / Humiliation
    ("G39", "defeat_humiliation", "الهزيمة والذل", [
        ("خ.س.ر", "suffer loss / lose contest", 1),
        ("خ.ذ.ل", "be deserted / left helpless", 2),
        ("ه.ز.م", "be routed / defeated in battle", 3),
        ("ذ.ل.ل", "be abased / subjected to contempt", 4),
        ("ق.م.ع", "be violently repressed / stamped out", 5),
    ]),
    # 40. Blame / Reproach
    ("G40", "blame_reproach", "اللوم والذم", [
        ("ع.ت.ب", "affectionate reproach between friends", 1),
        ("ل.و.م", "fault-finding / blame", 2),
        ("ذ.م.م", "censure / condemn character", 3),
        ("ق.د.ح", "disparage / slander sharply", 4),
        ("ه.ج.و", "satirize / publicly lampoon", 5),
    ]),
    # 41. Sickness / Disease
    ("G41", "sickness_disease", "المرض والسقم", [
        ("و.ع.ك", "mild indisposition / feverish malaise", 1),
        ("ع.ل.ل", "chronic ailment / nagging illness", 2),
        ("م.ر.ض", "standard illness / disease", 3),
        ("س.ق.م", "deep-seated wasting sickness", 4),
        ("د.ن.ف", "emaciating / terminal illness", 5),
    ]),
]


def evaluate_sound_intensity_correlation(
    groups: List[Tuple],
    n_perms: int = 10000,
    seed: int = 42,
) -> dict:
    """Run intra-group permutation test: does sound weight predict intensity rank?"""
    # Collect within-group pairwise comparisons
    # For every pair (rA, rB) in a group where rank(rA) < rank(rB):
    # Concordant if weight(rA) < weight(rB)
    # Discordant if weight(rA) > weight(rB)
    # Tie if weight(rA) == weight(rB)
    total_concordant = 0
    total_discordant = 0
    total_tied = 0
    total_pairs = 0

    group_details = []
    all_observed_rhos = []

    for gid, d_en, d_ar, members in groups:
        roots = [m[0] for m in members]
        ranks = [m[2] for m in members]
        weights = [compute_phonetic_weight(r) for r in roots]

        # Spearman rho within group
        if len(set(weights)) > 1:
            rho, _ = stats.spearmanr(ranks, weights)
            all_observed_rhos.append(float(rho))
        else:
            all_observed_rhos.append(0.0)

        # Pairwise concordance
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                total_pairs += 1
                r_diff = ranks[j] - ranks[i]  # positive since j > i
                w_diff = weights[j] - weights[i]
                if w_diff > 0:
                    total_concordant += 1
                elif w_diff < 0:
                    total_discordant += 1
                else:
                    total_tied += 1

        group_details.append({
            "group_id": gid,
            "domain_en": d_en,
            "domain_ar": d_ar,
            "n_roots": len(roots),
            "roots": roots,
            "ranks": ranks,
            "weights": weights,
            "mean_weight": float(np.mean(weights)),
        })

    obs_concordance_rate = (total_concordant + 0.5 * total_tied) / total_pairs
    obs_mean_rho = float(np.mean(all_observed_rhos))

    logger.info(
        "Observed: %d pairs, Concordant=%d, Discordant=%d, Tied=%d. Concordance Rate=%.4f, Mean Rho=%.4f",
        total_pairs, total_concordant, total_discordant, total_tied, obs_concordance_rate, obs_mean_rho
    )

    # Intra-group permutation test:
    # Under the null hypothesis, phonetic weights have no relationship to intensity ranks within each group.
    # We permute the ranks (or weights) independently within each group 10,000 times!
    rng = np.random.default_rng(seed)
    perm_concordances = np.zeros(n_perms, dtype=np.float32)
    perm_rhos = np.zeros(n_perms, dtype=np.float32)

    for p in range(n_perms):
        p_conc = 0
        p_disc = 0
        p_tied = 0
        p_rhos = []

        for gid, d_en, d_ar, members in groups:
            ranks = np.array([m[2] for m in members])
            weights = np.array([compute_phonetic_weight(m[0]) for m in members])
            # Permute weights within group
            perm_w = rng.permutation(weights)

            if len(set(perm_w)) > 1:
                r_val, _ = stats.spearmanr(ranks, perm_w)
                p_rhos.append(r_val)
            else:
                p_rhos.append(0.0)

            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    w_diff = perm_w[j] - perm_w[i]
                    if w_diff > 0:
                        p_conc += 1
                    elif w_diff < 0:
                        p_disc += 1
                    else:
                        p_tied += 1

        perm_concordances[p] = (p_conc + 0.5 * p_tied) / total_pairs
        perm_rhos[p] = np.mean(p_rhos)

    null_conc_mean = float(np.mean(perm_concordances))
    null_conc_std = float(np.std(perm_concordances))
    conc_diff = obs_concordance_rate - null_conc_mean
    conc_z = float(conc_diff / null_conc_std) if null_conc_std > 0 else 0.0
    conc_p = float(np.mean(perm_concordances >= obs_concordance_rate))

    null_rho_mean = float(np.mean(perm_rhos))
    null_rho_std = float(np.std(perm_rhos))
    rho_diff = obs_mean_rho - null_rho_mean
    rho_z = float(rho_diff / null_rho_std) if null_rho_std > 0 else 0.0
    rho_p = float(np.mean(perm_rhos >= obs_mean_rho))

    return {
        "n_groups": len(groups),
        "total_pairs": total_pairs,
        "concordant_pairs": total_concordant,
        "discordant_pairs": total_discordant,
        "tied_pairs": total_tied,
        "observed_concordance_rate": obs_concordance_rate,
        "null_concordance_mean": null_conc_mean,
        "null_concordance_std": null_conc_std,
        "concordance_z": conc_z,
        "concordance_p_value": conc_p,
        "observed_mean_spearman_rho": obs_mean_rho,
        "null_rho_mean": null_rho_mean,
        "null_rho_std": null_rho_std,
        "rho_z": rho_z,
        "rho_p_value": rho_p,
        "groups": group_details,
    }


def write_gold_tsv(groups: List[Tuple], tsv_path: Path):
    """Write TSV file with blank ismail_intensity_rank column."""
    lines = [
        "group_id\tdomain_en\tdomain_ar\troot\tgloss\tsound_weight\tproxy_intensity_rank\tismail_intensity_rank"
    ]
    for gid, d_en, d_ar, members in groups:
        for root, gloss, p_rank in members:
            w = compute_phonetic_weight(root)
            # Empty string for ismail_intensity_rank
            lines.append(f"{gid}\t{d_en}\t{d_ar}\t{root}\t{gloss}\t{w}\t{p_rank}\t")

    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Wrote gold synonym groups TSV to %s (%d total entries)", tsv_path, len(lines) - 1)


def main():
    logger.info("Building near-synonym groups (Total groups: %d)...", len(SYNONYM_DOMAINS))
    tsv_out = GOLD_DIR / "synonym_groups.tsv"
    write_gold_tsv(SYNONYM_DOMAINS, tsv_out)

    logger.info("Running intra-group permutation tests (10,000 perms)...")
    results = evaluate_sound_intensity_correlation(SYNONYM_DOMAINS, n_perms=10000, seed=42)

    res_out = RESULTS_DIR / "sound_intensity_eval.json"
    with open(res_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved sound intensity evaluation results to %s", res_out)


if __name__ == "__main__":
    main()
