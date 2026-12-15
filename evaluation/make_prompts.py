"""Writes prompts.json: our own annotated prompts (the ground truth).

Format of a row: split, category, prompt, objects, relations
    object   = "count name [color]"   (count "?" = no exact number)
    relation = (subject index, type, object index)
The TEAM MUST REVIEW these labels by hand before reporting results.
Change thresholds or rules using the "dev" rows only, never the "test" rows.
"""
import json
from pathlib import Path

L, R, A, B = "left_of", "right_of", "above", "below"
ROWS = [
    # ---- dev: tune on these ----
    ("dev", "single", "A red apple", ["1 apple red"], []),
    ("dev", "single", "A white cat", ["1 cat white"], []),
    ("dev", "count", "Two dogs", ["2 dog"], []),
    ("dev", "count", "Three yellow bananas", ["3 banana yellow"], []),
    ("dev", "color", "A blue car and a red bicycle", ["1 car blue", "1 bicycle red"], []),
    ("dev", "relation", "A cup to the left of a book", ["1 cup", "1 book"], [(0, L, 1)]),
    ("dev", "relation", "A clock above a chair", ["1 clock", "1 chair"], [(0, A, 1)]),
    ("dev", "combined", "Two red apples to the left of a green bottle", ["2 apple red", "1 bottle green"], [(0, L, 1)]),
    ("dev", "combined", "A black dog to the right of a white chair", ["1 dog black", "1 chair white"], [(0, R, 1)]),
    ("dev", "combined", "A yellow ball below a blue table", ["1 ball yellow", "1 table blue"], [(0, B, 1)]),
    # ---- test: frozen ----
    ("test", "single", "A green bottle", ["1 bottle green"], []),
    ("test", "single", "A brown horse", ["1 horse brown"], []),
    ("test", "single", "A yellow umbrella", ["1 umbrella yellow"], []),
    ("test", "single", "A black laptop", ["1 laptop black"], []),
    ("test", "count", "Two cats", ["2 cat"], []),
    ("test", "count", "Three chairs", ["3 chair"], []),
    ("test", "count", "Four oranges", ["4 orange"], []),
    ("test", "count", "Two birds", ["2 bird"], []),
    ("test", "count", "Five cups", ["5 cup"], []),
    ("test", "count", "Three books", ["3 book"], []),
    ("test", "color", "A red car and a green bench", ["1 car red", "1 bench green"], []),
    ("test", "color", "A white dog and a black cat", ["1 dog white", "1 cat black"], []),
    ("test", "color", "A blue vase and a yellow banana", ["1 vase blue", "1 banana yellow"], []),
    ("test", "color", "A pink backpack and a brown suitcase", ["1 backpack pink", "1 suitcase brown"], []),
    ("test", "color", "A purple balloon and an orange kite", ["1 balloon purple", "1 kite orange"], []),
    ("test", "color", "A green apple and a red cup", ["1 apple green", "1 cup red"], []),
    ("test", "relation", "A dog to the left of a bicycle", ["1 dog", "1 bicycle"], [(0, L, 1)]),
    ("test", "relation", "A bottle to the right of a laptop", ["1 bottle", "1 laptop"], [(0, R, 1)]),
    ("test", "relation", "A bird above a car", ["1 bird", "1 car"], [(0, A, 1)]),
    ("test", "relation", "A cat below a table", ["1 cat", "1 table"], [(0, B, 1)]),
    ("test", "relation", "A chair to the left of a television", ["1 chair", "1 television"], [(0, L, 1)]),
    ("test", "relation", "A kite above a bench", ["1 kite", "1 bench"], [(0, A, 1)]),
    ("test", "combined", "Two white cups to the left of a red teapot", ["2 cup white", "1 teapot red"], [(0, L, 1)]),
    ("test", "combined", "A blue book to the right of three green apples", ["1 book blue", "3 apple green"], [(0, R, 1)]),
    ("test", "combined", "A red balloon above two brown chairs", ["1 balloon red", "2 chair brown"], [(0, A, 1)]),
    ("test", "combined", "A black cat below a yellow clock", ["1 cat black", "1 clock yellow"], [(0, B, 1)]),
    ("test", "combined", "Three oranges to the left of a blue bowl", ["3 orange", "1 bowl blue"], [(0, L, 1)]),
    ("test", "combined", "A green car to the right of two black motorcycles", ["1 car green", "2 motorcycle black"], [(0, R, 1)]),
    ("test", "combined", "A white bird above a red fire hydrant", ["1 bird white", "1 fire hydrant red"], [(0, A, 1)]),
    ("test", "combined", "Two yellow ducks below a pink umbrella", ["2 duck yellow", "1 umbrella pink"], [(0, B, 1)]),
    # ---- hard: NLP evaluation only (ambiguity, negation, paraphrase) ----
    ("hard", "negation", "A table without a chair", ["1 table"], []),
    ("hard", "negation", "A park with no dogs", ["1 park"], []),
    ("hard", "vague", "Several red flowers", ["? flower red"], []),
    ("hard", "vague", "Some books on a desk", ["? book", "1 desk"], [(0, "on", 1)]),
    ("hard", "paraphrase", "On the left side of a blue chair there is a red ball", ["1 chair blue", "1 ball red"], [(1, L, 0)]),
    ("hard", "paraphrase", "The car is red and the bicycle is green", ["1 car red", "1 bicycle green"], []),
    ("hard", "reference", "A dog next to a cat. It is black", ["1 dog", "1 cat"], [(0, "next_to", 1)]),
    ("hard", "compound", "A traffic light above a stop sign", ["1 traffic light", "1 stop sign"], [(0, A, 1)]),
]
NEEDS_FLAG = {"negation", "vague", "reference"}


def parse_object(text):
    count, *words = text.split()
    color = None
    if len(words) > 1 and words[-1] in {"red", "green", "blue", "yellow", "orange", "purple",
                                        "pink", "brown", "black", "white"}:
        color = words.pop()
    return {"name": " ".join(words), "count": None if count == "?" else int(count), "color": color}


def build():
    return [{"id": f"p{i:02d}", "split": split, "category": cat, "prompt": prompt,
             "objects": [parse_object(o) for o in objs], "relations": [list(r) for r in rels],
             "needs_flag": cat in NEEDS_FLAG}
            for i, (split, cat, prompt, objs, rels) in enumerate(ROWS, 1)]


if __name__ == "__main__":
    path = Path(__file__).with_name("prompts.json")
    path.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"wrote {len(ROWS)} prompts to {path}")
