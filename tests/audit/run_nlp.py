"""Bounded, real cached Qwen evaluation. Run as python -m tests.audit.run_nlp is NOT required:
use python tests/audit/run_nlp.py --out outputs/audit/nlp-baseline.json --limit 18.
Gold annotations are hand-defined before inference, never copied from predictions.
"""
import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def assess(case, scene):
    expected = Counter(tuple(o) for o in case.get("objects", []))
    actual = Counter((o["name"], o.get("count"), o.get("color")) for o in scene["objects"])
    ids = {o["id"]: (o["name"], o.get("count"), o.get("color")) for o in scene["objects"]}
    relations = {(ids[r["subject_id"]], r["type"], ids[r["object_id"]]) for r in scene["relationships"]}
    inverse = {"right_of": "left_of", "below": "above"}
    def canonical(rels):
        return {(o, inverse[k], s) if k in inverse else (s, k, o) for s, k, o in rels}
    gold = {(tuple(case["objects"][s]), k, tuple(case["objects"][o])) for s,k,o in case.get("relations", [])}
    context = " ".join(scene.get("context", [])).lower()
    return {"objects": expected == actual,
            "relations": canonical(relations) == canonical(gold),
            "context": all(c in context for c in case.get("context", [])),
            "attributes": all(set(o["attributes"]) <= ({o["color"]} if o.get("color") else set()) for o in scene["objects"])}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=18)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--resume", action="store_true")
    args=ap.parse_args()
    from modules.NLP.qwen import understand_prompt
    from modules.NLP.qwen import UNDERSTANDING_PROMPT, UNDERSTANDING_EXAMPLES
    source_hash=hashlib.sha256((UNDERSTANDING_PROMPT+json.dumps(UNDERSTANDING_EXAMPLES)).encode()).hexdigest()
    cases=json.loads(Path(__file__).with_name("nlp_cases.json").read_text())
    if args.ids: cases=[c for c in cases if c["id"] in args.ids]
    results=json.loads(Path(args.out).read_text()) if args.resume and Path(args.out).exists() else []
    done={r["id"] for r in results}
    for case in cases[:args.limit]:
        if case["id"] in done: continue
        start=time.perf_counter()
        row={"id":case["id"],"prompt":case["prompt"],"understanding_instruction_sha256":source_hash}
        try:
            scene=understand_prompt(case["prompt"],allow_fallback=False)
            row.update(scene=scene,checks=assess(case,scene))
            row["passed"]=not case.get("reject") and all(row["checks"].values())
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}",passed=False)
            if hasattr(exc,"scene"): row["diagnostics"]=exc.scene
            if hasattr(exc,"errors"): row["errors"]=exc.errors
            attempts=row.get("diagnostics",{}).get("understanding",{}).get("attempts",[])
            if case.get("reject") and attempts:
                last=attempts[-1];reason=last.get("reason","")
                try: rejected=json.loads(last.get("decoded_response",""))
                except (ValueError,TypeError): rejected={}
                deliberate=reason.startswith(("Clarify negation or alternative requirements", "Clarify ambiguous object reference")) or (
                    rejected.get("needs_clarification") is True and
                    any(r in reason for r in rejected.get("clarification_reasons",[]) if isinstance(r,str)))
                row["passed"]=bool(deliberate)
                row["safe_semantic_rejection"]=bool(deliberate)
        row["seconds"]=round(time.perf_counter()-start,3)
        results.append(row)
        Path(args.out).write_text(json.dumps(results,indent=2),encoding="utf-8")
        print(case["id"],row["passed"],row.get("checks",row.get("error")),row["seconds"],flush=True)


if __name__=="__main__": main()
