"""The bounded generate -> inspect -> correct loop and the ablation variants.

The image generator and the evaluator are passed in, so this file needs no GPU and
can be tested with fakes.

    generate(prompt, seed) -> (PIL image, seconds)
    evaluator.evaluate(image, scene, original_prompt) -> EvaluationReport

Variants (proposal section 11):
    A   original prompt, one image
    B   NLP refined prompt, one image
    A3  original prompt, several seeds, verifier picks the best (equal-budget control)
    C   NLP prompt, several seeds, verifier picks the best (no rewrite)
    D   full system: C + targeted correction of failed requirements
"""
from __future__ import annotations

from dataclasses import dataclass, field

from modules.CV.output import EvaluationReport, rank_key

from .correction import build_correction

MAX_GENERATIONS = 3

#            (use NLP prompt, max generations, correct failures)
VARIANTS = {
    "A": (False, 1, False),
    "B": (True, 1, False),
    "A3": (False, MAX_GENERATIONS, False),
    "C": (True, MAX_GENERATIONS, False),
    "D": (True, MAX_GENERATIONS, True),
}


@dataclass
class Candidate:
    attempt: int
    seed: int
    prompt: str
    image: object
    report: EvaluationReport
    seconds: float


@dataclass
class LoopResult:
    variant: str
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def best(self) -> Candidate:
        # max() keeps the earliest candidate on a tie
        return max(self.candidates, key=lambda c: rank_key(c.report))


def run_variant(variant: str, prompt: str, scene: dict, generate, evaluator, seed: int = 42) -> LoopResult:
    use_nlp, budget, correct = VARIANTS[variant]
    base = scene.get("refined_prompt") if use_nlp else prompt
    base = base or prompt
    if base.rstrip('.') == prompt.rstrip('.'):     # only a full stop differs: same prompt
        base = prompt
    current = base
    result = LoopResult(variant)

    for attempt in range(budget):
        current_seed = (seed + attempt) % 2**32          # recorded seed schedule
        image, seconds = generate(current, current_seed)
        # every candidate is checked against ALL original requirements
        report = evaluator.evaluate(image, scene, prompt)
        result.candidates.append(Candidate(attempt + 1, current_seed, current, image, report, seconds))
        if report.all_passed or not report.checks:       # done, or nothing to verify
            break
        if correct:
            current = build_correction(base, scene, report.failed_checks())
    return result
