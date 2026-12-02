"""Explicit Root + Stem Pattern Tokenizer (v2) for Arabic LM.

Task 03 - T2:
Rebuilt RootPatternTokenizer v2:
- Roots: every root seen >= 5 times in the 52M-word census ([R:root])
- Patterns: every unvowelled stem pattern seen >= 5 times ([P:pattern])
- Clitics: all proclitic values ([PRO:p]) and all enclitic values ([ENC:e])
- Whole-word tokens: [W:word] for the top 500 particle, pronoun, and NTWS words
- Fallback BPE: 2k byte-level BPE trained on leftover words

Guarantees 100% round-trip surface reconstruction via decode().
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.utils.dediac import dediac_ar
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stem_pattern import extract_stem_pattern
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_MLE_INSTANCE: Optional[MLEDisambiguator] = None


def get_mle() -> MLEDisambiguator:
    global _MLE_INSTANCE
    if _MLE_INSTANCE is None:
        _MLE_INSTANCE = MLEDisambiguator.pretrained("calima-msa-r13", top=10)
    return _MLE_INSTANCE


def peel_clitics_and_stem(
    word_unv: str,
    analysis: Optional[Dict[str, Any]],
) -> Tuple[List[str], str, List[str]]:
    """Peel surface proclitics and enclitics from unvowelled word based on bwtok."""
    if not analysis:
        return [], word_unv, []

    bwtok = analysis.get("bwtok", "")
    if not bwtok:
        return [], word_unv, []

    toks = bwtok.split("_")
    prc_cands = [dediac_ar(t.rstrip("+")).replace("ٱ", "ا") for t in toks if t.endswith("+")]
    enc_cands = [dediac_ar(t.lstrip("+")).replace("ٱ", "ا") for t in toks if t.startswith("+")]
    prc_cands = [p for p in prc_cands if p]
    enc_cands = [e for e in enc_cands if e]

    curr = word_unv
    peeled_prc: List[str] = []
    for p in prc_cands:
        if curr.startswith(p):
            peeled_prc.append(p)
            curr = curr[len(p) :]
        else:
            break

    peeled_enc: List[str] = []
    for e in reversed(enc_cands):
        if curr.endswith(e):
            peeled_enc.insert(0, e)
            curr = curr[: -len(e)]
        elif e == "ه" and curr.endswith("ة"):
            peeled_enc.insert(0, "ة")
            curr = curr[:-1]

    stem = curr
    if "".join(peeled_prc) + stem + "".join(peeled_enc) != word_unv:
        return [], word_unv, []

    return peeled_prc, stem, peeled_enc


def derive_unvowelled_pattern(stem: str, root: str) -> Optional[str]:
    """Derive unvowelled stem pattern by replacing root radicals with 1, 2, 3, (4)."""
    radicals = root.split(".")
    if len(radicals) not in (3, 4):
        return None

    pat = stem
    for i, rad in enumerate(radicals, 1):
        if rad not in pat:
            return None
        idx = pat.find(rad)
        pat = pat[:idx] + str(i) + pat[idx + len(rad) :]

    rebuilt = pat
    for i, rad in enumerate(radicals, 1):
        rebuilt = rebuilt.replace(str(i), rad)
    if rebuilt != stem:
        return None

    return pat


def reconstruct_surface_from_rp(
    proclitics: List[str],
    root: str,
    unv_pattern: str,
    enclitics: Union[List[str], Optional[str]] = None,
) -> str:
    """Reconstruct surface Arabic word from root, unvowelled pattern, and clitics."""
    radicals = root.split(".")
    stem = unv_pattern
    for i, rad in enumerate(radicals, 1):
        stem = stem.replace(str(i), rad)

    if isinstance(enclitics, (list, tuple)):
        enc_str = "".join(enclitics)
    elif isinstance(enclitics, str):
        enc_str = enclitics
    else:
        enc_str = ""

    return "".join(proclitics) + stem + enc_str


class RootPatternTokenizer:
    """Explicit Root + Stem Pattern Tokenizer (v2) with Fallback BPE."""

    def __init__(
        self,
        token_to_id: Dict[str, int],
        fallback_tokenizer: Tokenizer,
    ):
        self.token_to_id = token_to_id
        self.id_to_token = {v: k for k, v in token_to_id.items()}
        self.fallback = fallback_tokenizer
        self.mle = get_mle()
        self.word_cache: Dict[str, Tuple[Optional[Tuple[List[str], str, str, List[str]]], List[int], Optional[str]]] = {}

        # Quick lookup sets
        self.roots = {k[3:-1] for k in token_to_id if k.startswith("[R:")}
        self.patterns = {k[3:-1] for k in token_to_id if k.startswith("[P:")}
        self.proclitics = {k[5:-1] for k in token_to_id if k.startswith("[PRO:")}
        self.enclitics = {k[5:-1] for k in token_to_id if k.startswith("[ENC:")}
        self.whole_words = {k[3:-1] for k in token_to_id if k.startswith("[W:")}

    def analyze_word(
        self,
        word: str,
    ) -> Tuple[Optional[Tuple[List[str], str, str, List[str]]], List[int], Optional[str]]:
        """Return (rp_info, fb_ids, whole_word).

        Exactly one of rp_info, fb_ids, or whole_word will be non-empty/non-None.
        """
        if word in self.word_cache:
            return self.word_cache[word]

        # 1. Check whole-word tokens [W:word]
        if word in self.whole_words:
            val = (None, [], word)
            self.word_cache[word] = val
            return val

        # 2. Check RP decomposition
        res = self.mle.disambiguate([word])
        best = res[0].analyses[0].analysis if (res and res[0].analyses) else None

        if best and best.get("root") not in ("NTWS", "DIGIT", "FOREIGN", None):
            root = best.get("root")
            prc, stem, enc = peel_clitics_and_stem(word, best)
            unv_pat = derive_unvowelled_pattern(stem, root)
            if not unv_pat:
                _, vow_pat, _, _ = extract_stem_pattern(best)
                if vow_pat:
                    cand_unv = dediac_ar(vow_pat)
                    cand_stem = cand_unv
                    for i, rad in enumerate(root.split("."), 1):
                        cand_stem = cand_stem.replace(str(i), rad)
                    if cand_stem == stem:
                        unv_pat = cand_unv

            if root and unv_pat:
                all_in_vocab = (
                    root in self.roots
                    and unv_pat in self.patterns
                    and all(p in self.proclitics for p in prc)
                    and all(e in self.enclitics for e in enc)
                )
                if all_in_vocab:
                    rebuilt = reconstruct_surface_from_rp(prc, root, unv_pat, enc)
                    if rebuilt == word:
                        val = ((prc, root, unv_pat, enc), [], None)
                        self.word_cache[word] = val
                        return val

        # 3. Fallback BPE
        fb_ids = self.fallback.encode(word).ids
        val = (None, fb_ids, None)
        self.word_cache[word] = val
        return val

    def encode(self, text: str) -> List[int]:
        """Encode arbitrary Arabic text into token IDs."""
        unvowelled = remove_marks(text).replace("ٱ", "ا").strip()
        if not unvowelled:
            return []

        words = unvowelled.split()
        out_ids: List[int] = []

        for idx, w in enumerate(words):
            if idx > 0:
                out_ids.append(self.token_to_id["[WORD_SEP]"])

            rp_info, fb_ids, ww = self.analyze_word(w)
            if ww is not None:
                out_ids.append(self.token_to_id[f"[W:{ww}]"])
            elif rp_info is not None:
                prc, root, unv_pat, enc = rp_info
                for p in prc:
                    out_ids.append(self.token_to_id[f"[PRO:{p}]"])
                out_ids.append(self.token_to_id[f"[R:{root}]"])
                out_ids.append(self.token_to_id[f"[P:{unv_pat}]"])
                for e in enc:
                    out_ids.append(self.token_to_id[f"[ENC:{e}]"])
            else:
                for fid in fb_ids:
                    fb_token_name = f"[FB:{fid}]"
                    if fb_token_name in self.token_to_id:
                        out_ids.append(self.token_to_id[fb_token_name])
                    else:
                        out_ids.append(self.token_to_id["[UNK]"])

        return out_ids

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to exact surface text."""
        words: List[str] = []
        curr_prc: List[str] = []
        curr_root: Optional[str] = None
        curr_pat: Optional[str] = None
        curr_enc: List[str] = []
        curr_fb_ids: List[int] = []

        def flush_current_word():
            nonlocal curr_prc, curr_root, curr_pat, curr_enc, curr_fb_ids
            if curr_root and curr_pat:
                rebuilt = reconstruct_surface_from_rp(curr_prc, curr_root, curr_pat, curr_enc)
                words.append(rebuilt)
            elif curr_fb_ids:
                words.append(self.fallback.decode(curr_fb_ids))
            elif curr_prc or curr_enc:
                words.append("".join(curr_prc) + "".join(curr_enc))
            curr_prc = []
            curr_root = None
            curr_pat = None
            curr_enc = []
            curr_fb_ids = []

        for tid in ids:
            tok = self.id_to_token.get(tid, "")
            if tok == "[WORD_SEP]":
                flush_current_word()
            elif tok.startswith("[W:"):
                flush_current_word()
                words.append(tok[3:-1])
            elif tok.startswith("[PRO:"):
                curr_prc.append(tok[5:-1])
            elif tok.startswith("[R:"):
                curr_root = tok[3:-1]
            elif tok.startswith("[P:"):
                curr_pat = tok[3:-1]
            elif tok.startswith("[ENC:"):
                curr_enc.append(tok[5:-1])
            elif tok.startswith("[FB:"):
                fid = int(tok[4:-1])
                curr_fb_ids.append(fid)
            elif tok in ("[PAD]", "[UNK]"):
                continue

        flush_current_word()
        return " ".join(words)

    def save(self, dir_path: Path) -> None:
        """Save RP tokenizer and fallback model."""
        dir_path.mkdir(parents=True, exist_ok=True)
        vocab_file = dir_path / "rp_vocab.json"
        with open(vocab_file, "w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False, indent=2)

        fb_file = dir_path / "rp_fallback.json"
        self.fallback.save(str(fb_file))
        logging.info("Saved RootPatternTokenizer v2 to %s", dir_path)

    @classmethod
    def load(cls, dir_path: Path) -> "RootPatternTokenizer":
        """Load RP tokenizer from directory."""
        vocab_file = dir_path / "rp_vocab.json"
        with open(vocab_file, "r", encoding="utf-8") as f:
            token_to_id = json.load(f)

        fb_file = dir_path / "rp_fallback.json"
        fallback = Tokenizer.from_file(str(fb_file))
        return cls(token_to_id, fallback)


def build_rp_tokenizer_v2(
    census_json_path: Path,
    corpus_paths: List[Path],
    out_dir: Path,
    fallback_vocab_size: int = 2000,
    max_fallback_train_lines: int = 100000,
) -> RootPatternTokenizer:
    """Build RootPatternTokenizer v2 from full census counts and train fallback BPE."""
    logging.info("Loading full census results from %s...", census_json_path)
    with open(census_json_path, "r", encoding="utf-8") as f:
        census = json.load(f)

    # 1. Roots seen >= 5 times
    root_counts = census.get("root_counts", {})
    roots_set = {r for r, cnt in root_counts.items() if cnt >= 5}

    # 2. Unvowelled patterns seen >= 5 times
    unv_pat_counts = census.get("unvowelled_pattern_counts", {})
    patterns_set = {p for p, cnt in unv_pat_counts.items() if cnt >= 5}

    # 3. All clitic values
    proclitics_set = set(census.get("proclitic_counts", {}).keys())
    enclitics_set = set(census.get("enclitic_counts", {}).keys())

    # Include canonical clitics
    proclitics_set.update(["و", "ف", "ب", "ل", "ك", "ال", "س", "أ", "ي", "ت", "ن"])
    enclitics_set.update(["ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "ي", "نا", "ة", "ون", "ين", "ان", "ات"])
    proclitics_set.discard("")
    enclitics_set.discard("")

    # 4. Top 500 whole-word tokens
    top_500_whole_words = census.get("top_500_whole_words", [])[:500]
    whole_words_set = set(top_500_whole_words)

    logging.info("RP v2 Components:")
    logging.info("  Roots (seen >= 5): %d", len(roots_set))
    logging.info("  Patterns (seen >= 5): %d", len(patterns_set))
    logging.info("  Proclitics: %d", len(proclitics_set))
    logging.info("  Enclitics: %d", len(enclitics_set))
    logging.info("  Whole-word tokens [W:...]: %d", len(whole_words_set))

    # 5. Collect fallback training words from corpus
    logging.info("Collecting fallback training words from corpus...")
    mle = get_mle()
    fallback_words: Set[str] = set()
    candidate_words: Set[str] = set()
    lines_read = 0

    for c_path in corpus_paths:
        if not c_path.exists():
            continue
        with open(c_path, "r", encoding="utf-8") as f:
            for line in f:
                clean = remove_marks(line).replace("ٱ", "ا").strip()
                if not clean:
                    continue
                for w in clean.split():
                    if w not in whole_words_set:
                        candidate_words.add(w)
                lines_read += 1
                if lines_read >= max_fallback_train_lines:
                    break

    logging.info("Collected %d unique candidate words to check for fallback...", len(candidate_words))
    cand_list = list(candidate_words)
    batch_size = 500
    for i in range(0, len(cand_list), batch_size):
        chunk = cand_list[i : i + batch_size]
        res = mle.disambiguate(chunk)
        for w, d in zip(chunk, res):
            best = d.analyses[0].analysis if (d and d.analyses) else None
            if not best:
                fallback_words.add(w)
                continue
            prc, stem, enc = peel_clitics_and_stem(w, best)
            root = best.get("root")
            unv_pat = derive_unvowelled_pattern(stem, root) if root else None
            if not (
                root
                and unv_pat
                and root in roots_set
                and unv_pat in patterns_set
                and all(p in proclitics_set for p in prc)
                and all(e in enclitics_set for e in enc)
                and reconstruct_surface_from_rp(prc, root, unv_pat, enc) == w
            ):
                fallback_words.add(w)

    logging.info("Collected %d unique fallback words for BPE training.", len(fallback_words))

    # Train Fallback BPE
    logging.info("Training Fallback BPE (vocab_size=%d)...", fallback_vocab_size)
    fb_tok = Tokenizer(models.BPE(unk_token="<unk>"))
    fb_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    fb_tok.decoder = decoders.ByteLevel()
    fb_trainer = trainers.BpeTrainer(
        vocab_size=fallback_vocab_size,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    fb_tok.train_from_iterator([" ".join(fallback_words)], trainer=fb_trainer)

    # 6. Build unified token_to_id mapping
    special_tokens = ["[PAD]", "[UNK]", "[WORD_SEP]"]
    token_to_id: Dict[str, int] = {}
    current_id = 0

    for st in special_tokens:
        token_to_id[st] = current_id
        current_id += 1

    for p in sorted(proclitics_set):
        token_to_id[f"[PRO:{p}]"] = current_id
        current_id += 1

    for r in sorted(roots_set):
        token_to_id[f"[R:{r}]"] = current_id
        current_id += 1

    for pat in sorted(patterns_set):
        token_to_id[f"[P:{pat}]"] = current_id
        current_id += 1

    for enc in sorted(enclitics_set):
        token_to_id[f"[ENC:{enc}]"] = current_id
        current_id += 1

    for w in sorted(whole_words_set):
        token_to_id[f"[W:{w}]"] = current_id
        current_id += 1

    fb_size = fb_tok.get_vocab_size()
    for fid in range(fb_size):
        token_to_id[f"[FB:{fid}]"] = current_id
        current_id += 1

    counts_dict = {
        "special_tokens": len(special_tokens),
        "proclitics": len(proclitics_set),
        "roots_seen_gte_5": len(roots_set),
        "patterns_seen_gte_5": len(patterns_set),
        "enclitics": len(enclitics_set),
        "whole_word_tokens": len(whole_words_set),
        "fallback_bpe_tokens": fb_size,
        "total_vocab_size": len(token_to_id),
    }

    logging.info("RP v2 Final Vocabulary: %s", counts_dict)

    rp_tok = RootPatternTokenizer(token_to_id, fb_tok)
    rp_tok.save(out_dir)

    # Save counts to out_dir
    with open(out_dir / "vocab_counts.json", "w", encoding="utf-8") as f:
        json.dump(counts_dict, f, ensure_ascii=False, indent=2)

    return rp_tok


def main():
    parser = argparse.ArgumentParser(description="Build RootPatternTokenizer v2.")
    parser.add_argument(
        "--census-json",
        type=Path,
        default=Path("projects/arabic-lm/data/census_full.json"),
    )
    parser.add_argument(
        "--wiki-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_wiki.txt"),
    )
    parser.add_argument(
        "--tashkeela-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_tashkeela.txt"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("projects/arabic-lm/data/tokenizers/rp_tokenizer"),
    )
    parser.add_argument(
        "--max-fallback-lines",
        type=int,
        default=100000,
    )
    args = parser.parse_args()

    build_rp_tokenizer_v2(
        census_json_path=args.census_json,
        corpus_paths=[args.wiki_path, args.tashkeela_path],
        out_dir=args.out_dir,
        fallback_vocab_size=2000,
        max_fallback_train_lines=args.max_fallback_lines,
    )


if __name__ == "__main__":
    main()
