"""Make a BLIND review sheet: a person judges the images without knowing the variant.

    python -m evaluation.make_review results/test

Creates results/test/review/{images/, review.csv, key.json}.
Give the reviewer only images/ and review.csv, and fill the "answer" column.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from pathlib import Path

PROMPTS = Path(__file__).with_name("prompts.json")
WORDS = {"left_of": "to the left of", "right_of": "to the right of", "above": "above", "below": "below"}


def questions(row):
    for o in row["objects"]:
        yield "count", o["name"], f"How many of '{o['name']}' can you see? (number)"
        if o["color"]:
            yield "color", o["name"], f"Is every '{o['name']}' {o['color']}? (yes/no)"
    for s, rtype, o in row["relations"]:
        if rtype in WORDS:
            a, b = row["objects"][s]["name"], row["objects"][o]["name"]
            yield "relation", f"{a}|{rtype}|{b}", f"Is the '{a}' {WORDS[rtype]} the '{b}'? (yes/no)"
    yield "quality", "", "Image quality from 1 (bad) to 5 (excellent)"


def main(run_dir=None):
    run = Path(run_dir or sys.argv[1])
    rows = {r["id"]: r for r in json.loads(PROMPTS.read_text(encoding="utf-8"))}
    results = [json.loads(line) for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    review = run / "review"
    if (review / "review.csv").exists():
        raise SystemExit("review.csv already exists (delete the review folder to start again)")
    (review / "images").mkdir(parents=True, exist_ok=True)

    pairs = sorted({(r["id"], r["image"]) for r in results})
    random.Random(0).shuffle(pairs)
    key = {}
    with (review / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "prompt", "type", "target", "question", "answer"])
        for n, (pid, image) in enumerate(pairs, 1):
            code = f"img{n:03d}"
            key[code] = {"id": pid, "image": image}
            shutil.copy(run / "images" / image, review / "images" / f"{code}.png")
            for qtype, target, text in questions(rows[pid]):
                writer.writerow([code, rows[pid]["prompt"], qtype, target, text, ""])
    (review / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(pairs)} images to review in {review}")


if __name__ == "__main__":
    main()
