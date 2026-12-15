"""Turn the filled review sheet into the final tables.

    python -m evaluation.summarize results/test

Human answers are the ground truth. The internal verifier's own score is NOT used
to say which variant is better; it is compared with the human answers instead.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PROMPTS = Path(__file__).with_name("prompts.json")
ORDER = ["A", "B", "A3", "C", "D"]
PAIRS = [("B", "A"), ("C", "B"), ("D", "C"), ("D", "A"), ("D", "A3")]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def pct(value):
    return "-" if value is None else f"{value:.1%}"


def gold_value(row, qtype, target):
    if qtype == "count":
        return next(o["count"] for o in row["objects"] if o["name"] == target)
    return True


def read_review(path, rows, key):
    """code -> list of (type, target, human value, correct?)"""
    answers = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line in csv.DictReader(f):
            text = line["answer"].strip().lower()
            if not text:
                raise SystemExit(f"Empty answer for {line['code']}: {line['question']}")
            qtype, target = line["type"], line["target"]
            if qtype in ("count", "quality"):
                value = int(text)
            elif text in ("yes", "y", "no", "n"):
                value = text.startswith("y")
            else:
                raise SystemExit(f"Write yes or no for {line['code']}, not {text!r}")
            row = rows[key[line["code"]]["id"]]
            correct = None if qtype == "quality" else value == gold_value(row, qtype, target)
            answers[line["code"]].append((qtype, target, value, correct))
    return answers


def bootstrap(diffs, rounds=10000):
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def find_check(report, kind, target):
    """The verifier's check for a human question (None if the NLP did not ask for it)."""
    for c in report["checks"]:
        if c["kind"] != kind:
            continue
        req = c["requirement"]
        if kind in ("presence", "count") and req.startswith(target + " "):
            return c
        if kind == "color" and req.startswith(target + " is "):
            return c
        if kind == "relation":
            a, rtype, b = target.split("|")
            words = {"left_of": ("left",), "right_of": ("right",), "above": ("above", "over"),
                     "below": ("below", "under", "beneath")}[rtype]
            if req.startswith(a + " ") and req.endswith(" " + b) and any(w in req.split() for w in words):
                return c
    return None


def summarize(run: Path):
    rows = {r["id"]: r for r in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    key = json.loads((run / "review" / "key.json").read_text(encoding="utf-8"))
    answers = read_review(run / "review" / "review.csv", rows, key)
    by_image = {(v["id"], v["image"]): answers[code] for code, v in key.items()}
    results = [json.loads(line) for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]

    table, strict = [], defaultdict(dict)
    for variant in ORDER:
        records = [r for r in results if r["variant"] == variant]
        if not records:
            continue
        per_type, quality = defaultdict(list), []
        for r in records:
            judged = by_image[(r["id"], r["image"])]
            for qtype, _, value, correct in judged:
                if qtype == "quality":
                    quality.append(value)
                else:
                    per_type[qtype].append(correct)
            strict[variant][r["id"]] = all(c for q, _, _, c in judged if q != "quality")
        table.append([variant, len(records), pct(mean(strict[variant].values())),
                      pct(mean(per_type["count"])), pct(mean(per_type["color"])),
                      pct(mean(per_type["relation"])), f"{mean(quality):.2f}",
                      f"{mean(r['generations'] for r in records):.2f}",
                      f"{mean(r['seconds'] for r in records):.1f}"])

    lines = [f"# Results: {run.name}", "", "## Variants (human review)", "",
             "| Variant | Prompts | Strict adherence | Count acc. | Color acc. | Relation acc. | Quality (1-5) | Generations | Seconds |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in table]

    lines += ["", "## Paired differences in strict adherence (95% bootstrap interval)", ""]
    for new, old in PAIRS:
        shared = sorted(strict.get(new, {}).keys() & strict.get(old, {}).keys())
        if not shared:
            continue
        diffs = [strict[new][i] - strict[old][i] for i in shared]
        low, high = bootstrap(diffs)
        lines.append(f"- {new} minus {old}: {mean(diffs):+.1%} (from {low:+.1%} to {high:+.1%}, n={len(shared)})")

    # ---- verifier (CV) against the human labels, one row per unique image ----
    seen, tp, fp, fn = set(), 0, 0, 0
    count_err, agree, unknown, total = [], defaultdict(list), 0, 0
    for r in results:
        image_key = (r["id"], r["image"])
        if image_key in seen:
            continue
        seen.add(image_key)
        for qtype, target, value, correct in by_image[image_key]:
            if qtype == "quality":
                continue
            if qtype == "count":
                if target in r["verifier_counts"]:
                    predicted = r["verifier_counts"][target]
                    count_err.append(abs(predicted - value))
                    tp += predicted > 0 and value > 0
                    fp += predicted > 0 and value == 0
                    fn += predicted == 0 and value > 0
                continue
            check = find_check(r["verifier"], qtype, target)
            if check is None:
                continue
            total += 1
            if check["status"] == "unknown":
                unknown += 1
            else:
                agree[qtype].append((check["status"] == "pass") == correct)
    lines += ["", "## CV engine against human labels", "",
              f"- Detection precision: {pct(tp / (tp + fp) if tp + fp else None)}",
              f"- Detection recall: {pct(tp / (tp + fn) if tp + fn else None)}",
              f"- Exact count accuracy: {pct(mean(e == 0 for e in count_err))}",
              f"- Count MAE: {mean(count_err):.2f}" if count_err else "- Count MAE: -",
              f"- Color accuracy (decided checks): {pct(mean(agree['color']))}",
              f"- Relation accuracy (decided checks): {pct(mean(agree['relation']))}",
              f"- Unknown rate (color + relation): {pct(unknown / total if total else None)}"]
    return "\n".join(lines) + "\n"


def main():
    run = Path(sys.argv[1])
    text = summarize(run)
    (run / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
