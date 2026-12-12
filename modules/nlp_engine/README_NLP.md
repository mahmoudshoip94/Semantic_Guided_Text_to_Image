# NLP engine: prompt -> scene graph (CPU only)

    pip install -r requirements-nlp.txt
    python -m spacy download en_core_web_sm
    python -m semantic_nlp "A small brown dog sitting next to a red car."
    python -m pytest -q tests

```python
from semantic_nlp import SemanticParser
parser = SemanticParser()          # load once
graph  = parser.parse("Two red apples to the left of a green bottle on a wooden table.")
```

## Output (the contract)
Required keys: `objects[id,name,attributes]`, `relationships[subject,relation,object]`, `refined_prompt`.
Extra keys (safe to ignore): `objects[].count/color`, `relationships[].type/subject_id/object_id/verifiable`,
`context`, `warnings`, `needs_clarification`.

* `type` is a canonical relation: `left_of, right_of, above, below` (verifiable by CV from 2D boxes),
  plus `next_to, near, in_front_of, behind, on, in` (kept, reported as unverified).
* `count = null` means "not specified" (e.g. "cats", "several dogs"): do not enforce it.
* `refined_prompt` is rendered from the graph only if nothing is dropped or reordered;
  otherwise it falls back to the user's original text (a warning explains why).

## Known limits (by design / honest)
* Verb relations (holding, wearing...), "of"/"with", negation, and "between" are not extracted; they trigger warnings.
* Relation attachment is positional (nearest object before/after the phrase); ambiguous cases ("A cat and a dog next to a tree") are flagged.
* Uses en_core_web_sm; parser mistakes on unusual sentences are possible. Needs gold-set evaluation (P/R/F1).
