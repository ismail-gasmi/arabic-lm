import sys
from pathlib import Path
SRC_DIR = Path("projects/arabic-lm/src")
sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import parse_ud_conllu
from structure.parse_frames import SentenceParser
from store.builder import StoreBuilder
from camel_tools.utils.dediac import dediac_ar

DEV_CONLLU = Path("projects/arabic-lm/data/external/UD_Arabic-PADT/ar_padt-ud-dev.conllu")
sents = parse_ud_conllu(DEV_CONLLU)

parser = SentenceParser()
builder = StoreBuilder(parser=parser)

disagreements = []

for s_idx, s in enumerate(sents):
    toks = s.get("tokens", [])
    tok_map = {t["id"]: t for t in toks}
    
    # Reader roles in G (which was used as reader benchmark in 19R2-3)
    reader_roles_g = parser.slot_filler.assign_sentence_roles(s, setting="G")
    
    # Store in C
    store = builder.build_paragraph_store([s], paragraph_id=f"p_{s_idx}", is_ud=True)
    
    events = store.events
    ev_by_verb = {}
    for e in events:
        if e.verb:
            ev_by_verb[dediac_ar(e.verb.surface)] = e
    
    for t in toks:
        if t.get("upos") != "VERB":
            continue
        v_id = t["id"]
        v_clean = dediac_ar(t["form"])
        
        # Gold nsubj
        gold_nsubj = None
        for c in toks:
            if c["head"] == v_id and c["deprel"].split(":")[0] == "nsubj":
                gold_nsubj = c
                break
        if not gold_nsubj:
            continue
        gold_head = dediac_ar(gold_nsubj["form"])
        
        # Reader doer
        reader_doer = None
        for c in toks:
            r_info = reader_roles_g.get(c["id"], {})
            if r_info.get("role") == "فاعل" and (c["head"] == v_id or reader_doer is None):
                reader_doer = c
                break
        reader_head = dediac_ar(reader_doer["form"]) if reader_doer else None
        reader_correct = (reader_head == gold_head or (reader_head and gold_head.endswith(reader_head)))
        
        # Store doer
        ev = ev_by_verb.get(v_clean)
        store_head = None
        if ev and ev.doer:
            store_head = dediac_ar(ev.doer.head) if ev.doer.head else dediac_ar(ev.doer.surface)
        store_correct = (store_head == gold_head or (store_head and gold_head.endswith(store_head)))
        
        if reader_correct and not store_correct:
            # Diagnose why store failed
            cause = "unknown"
            if ev is None:
                cause = "missing_event"
            elif ev.doer is None:
                cause = "doer_is_none"
            else:
                cause = f"wrong_doer_head: {store_head}"
            
            disagreements.append({
                "sent_idx": s_idx,
                "sent_id": s.get("meta", {}).get("sent_id"),
                "verb": v_clean,
                "gold_head": gold_head,
                "reader_head": reader_head,
                "store_head": store_head,
                "ev_found": ev is not None,
                "clause_span": ev.clause_span if ev else None,
                "cause": cause,
            })
            if len(disagreements) >= 50:
                break
    if len(disagreements) >= 50:
        break

print(f"Total disagreements found: {len(disagreements)}")
import collections
cause_counts = collections.Counter(d["cause"] for d in disagreements)
print("Cause breakdown:", dict(cause_counts))
print("\nFirst 20 cases:")
for i, d in enumerate(disagreements[:20], 1):
    print(f"#{i} sent={d['sent_id']} v={d['verb']} gold={d['gold_head']} reader={d['reader_head']} store={d['store_head']} cause={d['cause']}")
