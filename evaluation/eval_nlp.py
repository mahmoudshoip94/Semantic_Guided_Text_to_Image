"""NLP metrics against the annotated prompts (no GPU needed).

    python -m evaluation.eval_nlp                 # all splits
    python -m evaluation.eval_nlp --split test
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from modules.NLP.output import validate
from modules.NLP.parser import parse_prompt

PROMPTS = Path(__file__).with_name("prompts.json")


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 1.0
    r = tp / n_gold if n_gold else 1.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def graph_sets(objects, relations):
    names = Counter(o["name"] for o in objects)
    colors = Counter((o["name"], o["color"]) for o in objects if o.get("color"))
    return names, colors, Counter(relations)


def evaluate(rows, parse=parse_prompt):
    totals = {k: [0, 0, 0] for k in ("objects", "colors", "relations")}   # tp, predicted, gold
    count_ok = count_total = exact = valid = preserved = flag_ok = flag_total = 0
    errors = []
    for row in rows:
        graph = parse(row["prompt"])
        gold = row["objects"]
        pred = graph["objects"]
        g = graph_sets(gold, [(gold[s]["name"], t, gold[o]["name"]) for s, t, o in row["relations"]])
        p = graph_sets(pred, [(r["subject"], r["type"], r["object"]) for r in graph["relationships"]])
        for key, gs, ps in zip(totals, g, p):
            totals[key][0] += sum((gs & ps).values())
            totals[key][1] += sum(ps.values())
            totals[key][2] += sum(gs.values())

        pred_counts = {o["name"]: o["count"] for o in pred}
        row_counts_ok = True
        for o in gold:
            count_total += 1
            ok = o["name"] in pred_counts and pred_counts[o["name"]] == o["count"]
            count_ok += ok
            row_counts_ok &= ok
        match = g == p and row_counts_ok
        exact += match
        valid += not validate(graph, row["prompt"])
        low = graph["refined_prompt"].lower()
        preserved += all(o["name"] in low and (o["color"] or "") in low for o in gold)
        if row["needs_flag"]:
            flag_total += 1
            flag_ok += bool(graph["warnings"])
        if not match:
            errors.append({"id": row["id"], "prompt": row["prompt"],
                           "expected": {"objects": gold, "relations": row["relations"]},
                           "got": {"objects": pred, "relations": graph["relationships"]}})
    n = len(rows)
    return {
        "prompts": n,
        **{k: prf(*v) for k, v in totals.items()},
        "exact_count_accuracy": round(count_ok / count_total, 3) if count_total else None,
        "graph_exact_match": round(exact / n, 3),
        "schema_validity": round(valid / n, 3),
        "semantic_preservation": round(preserved / n, 3),
        "ambiguity_flagged": f"{flag_ok}/{flag_total}",
    }, errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "hard"])
    ap.add_argument("--out", default="results/nlp")
    args = ap.parse_args(argv)
    rows = json.loads(PROMPTS.read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report, all_errors = {}, {}
    for split in [args.split] if args.split else ["dev", "test", "hard"]:
        report[split], all_errors[split] = evaluate([r for r in rows if r["split"] == split])
    (out / "nlp_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "nlp_errors.json").write_text(json.dumps(all_errors, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
