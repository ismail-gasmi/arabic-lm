"""
Arabic Pronoun Linker & Coreference Resolution v1 (Task 20 Step L2).

Resolves pronouns (attached, separate, mustatir) to antecedent entity mentions
within paragraph stores using:
  1. Linguistic rule heuristics from `rules/pronoun_links.yaml`
     - Gender and number agreement (including non-human plural -> feminine singular)
     - Subject preference (فاعل / مبتدأ of previous clause preferred)
     - Recency / minimal token distance
  2. Small Logistic Regression classifier trained on silver unambiguous pairs
     (cases where exactly one candidate agrees in gender and number).
"""

from __future__ import annotations

import math
import pickle
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

import sys
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar
from pronoun.finder import PronounFinder, PronounMention
from store.schema import EntityRecord, LinkRecord, ParagraphStore

logger = logging.getLogger("pronoun_linker")

HUMAN_LEMMAS = {
    "طالب", "معلم", "طبيب", "رجل", "امرأة", "ولد", "بنت", "شخص", "إنسان", "طفل",
    "وزير", "رئيس", "ملك", "أمير", "قائد", "عالم", "كاتب", "أستاذ", "مهندس", "مدير",
    "صديق", "أب", "أم", "أخ", "أخت", "ابن", "ابنة", "سفير", "باحث", "مواطن", "نائب",
    "شعب", "ناس", "رجال", "نساء", "علماء", "أطباء", "معلمون", "طلاب", "وزراء", "رؤساء",
}


@dataclass
class PronounCandidate:
    entity_id: str
    head_word: str
    clean_word: str
    gender: str  # "m", "f", "na"
    number: str  # "s", "d", "p", "na"
    definiteness: str
    is_human: bool
    last_token_idx: int
    last_sent_id: int
    last_clause_id: Optional[str]
    last_role: str  # "doer", "topic", "receiver", "possessor", "object_prep", "other"
    token_distance: int
    sentence_distance: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PronounLinkResult:
    pronoun: PronounMention
    best_candidate: Optional[PronounCandidate]
    rule_score: float
    clf_score: float
    agreement_type: str  # "exact", "non_human_plural", "underspecified", "none"
    is_unambiguous: bool  # exactly one agreeing candidate
    candidate_count: int
    link_record: Optional[LinkRecord] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pronoun": self.pronoun.to_dict(),
            "best_candidate": self.best_candidate.to_dict() if self.best_candidate else None,
            "rule_score": round(self.rule_score, 4),
            "clf_score": round(self.clf_score, 4),
            "agreement_type": self.agreement_type,
            "is_unambiguous": self.is_unambiguous,
            "candidate_count": self.candidate_count,
            "link_record": self.link_record.to_dict() if self.link_record else None,
        }


class PronounLinker:
    """
    Resolves Arabic pronouns to antecedent entity records in ParagraphStore.
    """

    def __init__(
        self,
        finder: Optional[PronounFinder] = None,
        clf_model_path: Optional[Path] = None,
    ):
        self.finder = finder if finder is not None else PronounFinder(use_camel=True)
        self.clf: Optional[LogisticRegression] = None
        if clf_model_path and clf_model_path.exists():
            try:
                with open(clf_model_path, "rb") as f:
                    self.clf = pickle.load(f)
            except Exception as e:
                logger.warning("Failed to load pronoun clf model from %s: %s", clf_model_path, e)

    def extract_candidates(
        self,
        pronoun: PronounMention,
        store: ParagraphStore,
    ) -> List[PronounCandidate]:
        """
        Extracts all entity mentions that appear BEFORE the pronoun in the paragraph.
        """
        candidates: List[PronounCandidate] = []
        words = store.text.split()
        clean_words = [dediac_ar(w) for w in words]

        for ent in store.entities:
            # Find the most recent mention of this entity that occurs before the pronoun
            best_mention = None
            best_token_idx = -1
            clean_head = ent.clean_word or dediac_ar(ent.head_word)
            norm_head = clean_head[:-1] if clean_head.endswith(("ة", "ت")) and len(clean_head) > 3 else clean_head

            # Search backward from pronoun's global token index
            for idx in range(min(len(words) - 1, pronoun.global_word_index - 1), -1, -1):
                cw = clean_words[idx]
                if (
                    cw == clean_head
                    or cw.endswith(clean_head)
                    or cw.startswith(clean_head)
                    or cw.startswith(norm_head)
                    or any(cw == dediac_ar(m.surface) or cw.endswith(dediac_ar(m.surface)) for m in ent.mentions)
                ):
                    best_token_idx = idx
                    break

            # Pick the most relevant mention for this entity preceding the pronoun
            for m in ent.mentions:
                m_sent = int(m.sent_id) if str(m.sent_id).isdigit() else 1
                if m_sent <= pronoun.sent_id:
                    best_mention = m

            # If not found by exact token match, use mention's position
            if best_token_idx == -1 and best_mention:
                best_token_idx = max(0, pronoun.global_word_index - 3)

            # Fallback if entity has no mentions recorded or token not matched
            if best_token_idx == -1 and pronoun.global_word_index > 0:
                best_token_idx = 0

            if best_token_idx >= 0 and best_token_idx < pronoun.global_word_index:
                tok_dist = pronoun.global_word_index - best_token_idx
                sent_dist = max(0, pronoun.sent_id - (int(best_mention.sent_id) if best_mention else 1))

                # Determine syntactic role
                last_role = "other"
                if best_mention:
                    m_role = best_mention.meaning_role
                    if m_role in ("doer", "receiver", "topic", "possessor", "object_prep"):
                        last_role = m_role
                    elif best_mention.grammar_role in ("فاعل", "نائب فاعل"):
                        last_role = "doer" if best_mention.grammar_role == "فاعل" else "receiver"
                    elif best_mention.grammar_role in ("مبتدأ", "اسم إن", "اسم كان"):
                        last_role = "topic"

                # Check if human
                lemma = ent.lemma or clean_head
                is_human = (lemma in HUMAN_LEMMAS)

                candidates.append(PronounCandidate(
                    entity_id=ent.id,
                    head_word=ent.head_word,
                    clean_word=clean_head,
                    gender=ent.gender,
                    number=ent.number,
                    definiteness=ent.definiteness,
                    is_human=is_human,
                    last_token_idx=best_token_idx,
                    last_sent_id=int(best_mention.sent_id) if best_mention else 1,
                    last_clause_id=best_mention.record_id if best_mention else None,
                    last_role=last_role,
                    token_distance=tok_dist,
                    sentence_distance=sent_dist,
                ))

        # Sort by proximity (nearest first)
        candidates.sort(key=lambda c: c.token_distance)
        return candidates

    def evaluate_agreement(
        self,
        pronoun: PronounMention,
        cand: PronounCandidate,
    ) -> Tuple[bool, float, str]:
        """
        Evaluates grammatical agreement between pronoun and antecedent candidate.
        Returns (agrees, agreement_weight, match_type).
        """
        p_gen = pronoun.gender
        p_num = pronoun.number
        c_gen = cand.gender
        c_num = cand.number

        # 1. Exact match on gender and number
        if p_gen == c_gen and p_num == c_num:
            return True, 1.0, "exact"

        # 2. Non-human plural agreement (جمع غير عاقل معامل معاملة المفرد المؤنث)
        # 3fs pronoun (ـها، هي، [هي]) matches plural non-human entity
        if p_gen == "f" and p_num == "s" and c_num == "p" and not cand.is_human:
            return True, 0.95, "non_human_plural"

        # 3. Underspecified neutral agreements (e.g. dual هما, or na gender)
        if (p_gen in ("any", "na") or c_gen in ("any", "na")) and (p_num == c_num or p_num == "s"):
            return True, 0.85, "underspecified"

        # 4. First person plural (نحن، نا) matching plural entity
        if pronoun.person == "1" and p_num == "p" and c_num == "p":
            return True, 0.80, "underspecified"

        return False, 0.0, "mismatch"

    def score_candidate_rule(
        self,
        pronoun: PronounMention,
        cand: PronounCandidate,
    ) -> Tuple[float, str]:
        """
        Scores a candidate using linguistic rule weights from `rules/pronoun_links.yaml`.
        """
        agrees, ag_weight, ag_type = self.evaluate_agreement(pronoun, cand)
        if not agrees:
            return 0.0, ag_type

        # Role Salience (فاعل / مبتدأ heavily preferred)
        role_weights = {
            "doer": 0.35,
            "topic": 0.30,
            "receiver": 0.15,
            "possessor": 0.10,
            "object_prep": 0.05,
            "other": 0.02,
        }
        role_score = role_weights.get(cand.last_role, 0.02)

        # Clause / Sentence Distance Salience
        if cand.sentence_distance == 0:
            clause_bonus = 0.35
        elif cand.sentence_distance == 1:
            clause_bonus = 0.25
        elif cand.sentence_distance == 2:
            clause_bonus = 0.15
        else:
            clause_bonus = 0.05

        # Recency / Token Distance Decay: exp(-0.03 * delta_tokens)
        dist_decay = math.exp(-0.03 * max(1, cand.token_distance))

        # Combined Rule Score
        score = ag_weight * (0.40 * role_score + 0.30 * clause_bonus + 0.30 * dist_decay)
        # Normalize score into [0, 1] range
        normalized_score = min(1.0, max(0.0, score * 2.0))
        return normalized_score, ag_type

    def extract_features(
        self,
        pronoun: PronounMention,
        cand: PronounCandidate,
    ) -> np.ndarray:
        """
        Extracts 12-dimensional numerical feature vector for the (pronoun, candidate) pair.
        """
        agrees, ag_weight, ag_type = self.evaluate_agreement(pronoun, cand)
        tok_dist_norm = min(50.0, float(cand.token_distance)) / 50.0
        sent_dist_norm = min(5.0, float(cand.sentence_distance)) / 5.0

        feat = [
            tok_dist_norm,                                           # 0: token distance
            sent_dist_norm,                                          # 1: sentence distance
            1.0 if ag_type == "exact" else 0.0,                     # 2: exact agreement
            1.0 if ag_type == "non_human_plural" else 0.0,          # 3: non-human plural
            1.0 if ag_type == "underspecified" else 0.0,            # 4: underspecified
            1.0 if cand.last_role == "doer" else 0.0,               # 5: candidate is doer (فاعل)
            1.0 if cand.last_role == "topic" else 0.0,              # 6: candidate is topic (مبتدأ)
            1.0 if cand.last_role == "receiver" else 0.0,           # 7: candidate is receiver (مفعول به)
            1.0 if cand.sentence_distance == 0 else 0.0,            # 8: same sentence
            1.0 if cand.sentence_distance == 1 else 0.0,            # 9: previous sentence
            1.0 if pronoun.pronoun_type == "attached" else 0.0,     # 10: attached pronoun
            1.0 if pronoun.pronoun_type == "mustatir" else 0.0,     # 11: hidden verbal subject
        ]
        return np.array(feat, dtype=np.float32)

    def train_classifier(self, training_stores: List[ParagraphStore]) -> LogisticRegression:
        """
        Trains Logistic Regression on silver unambiguous pairs
        (cases where exactly one candidate agrees in gender and number).
        """
        X: List[np.ndarray] = []
        y: List[int] = []

        for store in training_stores:
            pronouns = self.finder.find_pronouns(store)
            for p in pronouns:
                candidates = self.extract_candidates(p, store)
                if not candidates:
                    continue

                agreeing_cands = [c for c in candidates if self.evaluate_agreement(p, c)[0]]
                # Silver filter: exactly one candidate agrees!
                if len(agreeing_cands) == 1:
                    pos_cand = agreeing_cands[0]
                    X.append(self.extract_features(p, pos_cand))
                    y.append(1)

                    # Negative examples: non-agreeing candidates
                    for neg_cand in candidates:
                        if neg_cand.entity_id != pos_cand.entity_id:
                            X.append(self.extract_features(p, neg_cand))
                            y.append(0)

        if not X or sum(y) == 0:
            logger.warning("No silver training pairs found. Initializing baseline weights.")
            clf = LogisticRegression(class_weight="balanced")
            # Fit dummy to initialize
            X_dummy = np.zeros((4, 12), dtype=np.float32)
            X_dummy[0, 2] = 1.0  # positive: exact agreement
            X_dummy[1, 5] = 1.0  # positive: doer
            y_dummy = np.array([1, 1, 0, 0])
            clf.fit(X_dummy, y_dummy)
            self.clf = clf
            return clf

        X_mat = np.vstack(X)
        y_arr = np.array(y, dtype=np.int32)

        clf = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42)
        clf.fit(X_mat, y_arr)
        self.clf = clf
        logger.info("Trained Logistic Regression on %d silver pairs (positive: %d, negative: %d)", len(y), sum(y), len(y) - sum(y))
        return clf

    def link_store_pronouns(
        self,
        store: ParagraphStore,
        method: str = "hybrid",  # "rule", "clf", "hybrid"
    ) -> Tuple[ParagraphStore, List[PronounLinkResult]]:
        """
        Resolves pronouns in the ParagraphStore and appends LinkRecord(type='pronoun') to store.links.
        """
        pronouns = self.finder.find_pronouns(store)
        results: List[PronounLinkResult] = []

        existing_link_count = len(store.links)

        for p_idx, pron in enumerate(pronouns, 1):
            candidates = self.extract_candidates(pron, store)
            agreeing = [c for c in candidates if self.evaluate_agreement(pron, c)[0]]
            is_unambiguous = (len(agreeing) == 1)

            best_cand: Optional[PronounCandidate] = None
            best_rule_score = 0.0
            best_clf_score = 0.0
            best_ag_type = "none"

            if agreeing:
                # 1. Rule scoring
                cand_rule_scores = [(c, *self.score_candidate_rule(pron, c)) for c in agreeing]
                cand_rule_scores.sort(key=lambda t: t[1], reverse=True)
                top_rule_cand, top_rule_score, top_rule_ag = cand_rule_scores[0]
                best_rule_score = top_rule_score
                best_ag_type = top_rule_ag

                # 2. Classifier scoring (if available)
                top_clf_cand = top_rule_cand
                top_clf_score = top_rule_score
                if self.clf is not None:
                    feats = np.vstack([self.extract_features(pron, c) for c in agreeing])
                    probs = self.clf.predict_proba(feats)[:, 1]
                    best_prob_idx = int(np.argmax(probs))
                    top_clf_cand = agreeing[best_prob_idx]
                    top_clf_score = float(probs[best_prob_idx])

                best_clf_score = top_clf_score

                if method == "rule":
                    best_cand = top_rule_cand
                elif method == "clf" and self.clf is not None:
                    best_cand = top_clf_cand
                else:  # hybrid
                    # Combine rule and clf
                    best_cand = top_rule_cand if top_rule_score >= top_clf_score else top_clf_cand

            link_rec: Optional[LinkRecord] = None
            link_conf = max(best_rule_score, best_clf_score)

            if best_cand is not None and link_conf >= 0.30:
                link_id = f"link_pron_{existing_link_count + len(results) + 1}"
                link_rec = LinkRecord(
                    id=link_id,
                    from_id=pron.id,
                    to_id=best_cand.entity_id,
                    type="pronoun",
                    confidence=round(link_conf, 3),
                )
                store.links.append(link_rec)

            res = PronounLinkResult(
                pronoun=pron,
                best_candidate=best_cand,
                rule_score=best_rule_score,
                clf_score=best_clf_score,
                agreement_type=best_ag_type,
                is_unambiguous=is_unambiguous,
                candidate_count=len(agreeing),
                link_record=link_rec,
            )
            results.append(res)

        return store, results
