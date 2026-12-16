"""Immutable requirements, bounded correction, and monotonic best-candidate selection."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
import logging
from modules.CV.output import EvaluationReport, Check, PASS, FAIL, UNKNOWN, rank_key
from modules.NLP.output import require_generation_ready
from .correction import CorrectionPlan, plan_correction

LOG = logging.getLogger("uvicorn.error.correction")

MAX_GENERATIONS = 3
EVALUATION_VARIANTS = {"A": "direct", "B": "transformer_optimization", "C": "transformer_feedback"}
EVALUATION_MODES = set(EVALUATION_VARIANTS.values())
# Legacy internal variants; explicit evaluation_mode takes priority.
VARIANTS = {
    "A": (False, 1, False), "B": (True, 1, False),
    "A3": (False, MAX_GENERATIONS, False), "C": (True, MAX_GENERATIONS, False),
    "D": (True, MAX_GENERATIONS, True),
}
SELECTION_POLICY = ("Highest supported-constraint pass fraction, then fewer confirmed failures, "
                    "then CLIP prompt-image similarity; earliest attempt on an exact tie. "
                    "Unverified images cannot replace verified ones. Neither score measures image quality.")


@dataclass
class Candidate:
    attempt: int
    seed: int
    prompt: str
    image: object
    report: EvaluationReport
    seconds: float
    verified: bool = True
    error: str | None = None
    corrections: list[dict] = field(default_factory=list)
    correction_notes: list[str] = field(default_factory=list)
    token_counts: list[dict] = field(default_factory=list)
    comparison: dict = field(default_factory=dict)
    selection_reason: str = ""
    best_after_attempt: int | None = None
    correction_source_attempt: int | None = None
    correction: dict = field(default_factory=dict)


@dataclass
class LoopResult:
    variant: str
    candidates: list[Candidate] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stop_reason: str = ""
    _best_index: int | None = None
    correction_events: list[dict] = field(default_factory=list)

    @property
    def best(self) -> Candidate:
        if self._best_index is not None:
            return self.candidates[self._best_index]
        return max(self.candidates, key=lambda c: (c.verified, *rank_key(c.report)))


def _key(check):
    return check.kind, tuple(check.object_ids), check.requirement


def _consistent_report(report, template):
    """Missing checks remain UNKNOWN; dropping checks can never inflate adherence."""
    if template is None:
        return report
    actual = {_key(c): c for c in report.checks}
    checks = []
    for expected in template:
        check = actual.pop(_key(expected), None)
        if check is None:
            check = Check(expected.kind, expected.requirement, "Verification evidence unavailable",
                          UNKNOWN, list(expected.object_ids))
            report.warnings.append(f"Missing check retained as UNKNOWN: {expected.requirement}")
        checks.append(check)
    if actual:
        report.warnings.append("Unexpected checks excluded from original supported-constraint scoring")
    report.checks = checks
    return report


def _comparison(previous, current):
    result = {"previous_attempt": previous.attempt if previous else None,
              "score_delta": round(current.report.score - previous.report.score, 3) if previous else None,
              "improvements": [], "regressions": [], "uncertainty_changes": [], "new_failures": []}
    if previous is None:
        return result
    before = {_key(c): c.status for c in previous.report.checks}
    for c in current.report.checks:
        old = before.get(_key(c), UNKNOWN)
        if old == c.status:
            continue
        change = {"requirement": c.requirement, "object_ids": list(c.object_ids),
                  "before": old, "after": c.status}
        if c.status == PASS:
            result["improvements"].append(change)
        elif old == PASS and c.status == FAIL:
            result["regressions"].append(change)
        elif c.status == FAIL:
            result["new_failures"].append(change)
        else:
            result["uncertainty_changes"].append(change)
    return result


def _selection_reason(candidate, incumbent):
    if incumbent is None:
        return "First available candidate"
    if candidate.verified != incumbent.verified:
        return "Completed verification takes priority over unavailable verification"
    a, b = candidate.report, incumbent.report
    if a.score != b.score:
        return f"Semantic adherence {a.score:.1%} versus best {b.score:.1%}"
    if a.failed != b.failed:
        return f"Equal adherence; {a.failed} confirmed failures versus best {b.failed}"
    if rank_key(a)[-1] != rank_key(b)[-1]:
        return "Equal constraint results; CLIP prompt-image similarity used only as a tie-break"
    return "Exact ranking tie; the earlier best candidate is retained"


def run_variant(variant: str, prompt: str, scene: dict, generate, evaluator, seed: int = 42,
                progress=None, prompt_validator=None, correction_method="rule_based",
                evaluation_mode=None, verify=True, full_workflow=False) -> LoopResult:
    if correction_method not in {"rule_based", "transformer"}:
        raise ValueError("Unknown correction method")
    LOG.info("Feedback loop requested_method=%s variant=%s", correction_method, variant)
    # Never expose the trusted snapshot to a consumer that might mutate its input.
    original = deepcopy(scene)
    require_generation_ready(original, prompt)
    use_nlp, budget, correct = VARIANTS[variant]
    if evaluation_mode is not None:
        if evaluation_mode not in EVALUATION_MODES:
            raise ValueError("Unknown evaluation mode")
        correct = evaluation_mode == "transformer_feedback"
        budget = MAX_GENERATIONS if correct and verify else 1
        correction_method = "rule_based" if evaluation_mode == "direct" else "transformer"
    if full_workflow:
        correction_method = "transformer"
        correct = True
        budget = MAX_GENERATIONS
    if not verify and not full_workflow:
        budget = 1
    budget = min(budget, MAX_GENERATIONS)
    # Full correction preserves the user's exact text, including unsupported details.
    base = prompt if correct or evaluation_mode is not None else ((original.get("refined_prompt") if use_nlp else prompt) or prompt)
    if base.rstrip('.') == prompt.rstrip('.'):
        base = prompt
    result = LoopResult(variant)
    plan = CorrectionPlan(base)
    plan.audit = {"requested_method": correction_method, "method": "direct", "executed_method": "direct",
                  "strategy": "Original user input", "reason": "Direct SDXL; no Transformer",
                  "transformer_invoked": False, "purpose": "initial_generation"}
    if correction_method == "transformer":
        from .transformer import transformer_plan
        if progress:
            progress({"stage": "optimizing", "attempt": 1, "max_attempts": budget,
                      "message": "Optimizing original requirements with Qwen before initial generation"})
        plan = transformer_plan(prompt, deepcopy(original), None, [], prompt_validator, progress,
                                initial=True, allow_fallback=False)
        result.correction_events.append({"after_attempt": 0, "source_attempt": None, "prompt": plan.prompt,
            "used_for_generation": False,
            "applied": bool(plan.applied), "targets": deepcopy(plan.applied), "decision": plan.reason,
            "skipped": list(plan.skipped), **deepcopy(plan.audit)})
    if prompt_validator:
        if progress:
            progress({"stage": "checking_tokens", "message": "Checking both SDXL token limits; first model load may take longer"})
        plan.token_counts = prompt_validator(plan.prompt)
    template = None
    source_attempt = None

    def record(image, seconds, report, attempt, current_seed, verified=True, error=None):
        nonlocal template
        report = _consistent_report(report, template)
        if verified and template is None:
            template = deepcopy(report.checks)
        candidate = Candidate(attempt, current_seed, plan.prompt, image, report, seconds, verified, error,
                              deepcopy(plan.applied), list(plan.skipped), deepcopy(plan.token_counts),
                              correction_source_attempt=source_attempt)
        candidate.correction = deepcopy(plan.audit)
        previous = result.candidates[-1] if result.candidates else None
        candidate.comparison = _comparison(previous, candidate)
        incumbent = result.best if result.candidates else None
        selected = incumbent is None or (candidate.verified, *rank_key(report)) > (incumbent.verified, *rank_key(incumbent.report))
        candidate.selection_reason = ("Selected: " if selected else "Not selected: ") + _selection_reason(candidate, incumbent)
        result.candidates.append(candidate)
        if selected:
            result._best_index = len(result.candidates) - 1
        candidate.best_after_attempt = result.best.attempt

    for attempt in range(1, budget + 1):
        current_seed = seed + attempt - 1
        if progress:
            progress({"stage": "waiting_gpu", "message": "Waiting for GPU / preparing generation",
                      "attempt": attempt, "max_attempts": budget})
        try:
            executed = plan.audit.get("executed_method", plan.audit.get("method"))
            if plan.applied and correction_method == "transformer" and executed != "transformer" and not plan.audit.get("fallback_reason"):
                raise RuntimeError("Refusing an unaudited Rule-Based prompt for a Transformer request")
            if executed == "transformer" and plan.prompt != plan.audit.get("validated_prompt"):
                raise RuntimeError("Accepted Transformer prompt was changed before generation")
            plan.audit["generation_prompt"] = plan.prompt
            plan.audit["seed"] = current_seed
            plan.audit["base_seed"] = seed
            if progress:
                progress({"stage": "waiting_gpu", "planned_prompt_context": {
                    "attempt": attempt, "seed": current_seed, "prompt": plan.prompt,
                    "original_prompt": prompt, "previous_prompt": result.candidates[-1].prompt if result.candidates else prompt,
                    "executed_method": executed, "correction": deepcopy(plan.audit)}})
            LOG.info("Image attempt=%s seed=%s requested=%s executed=%s SDXL_prompt=%r",
                     attempt, current_seed, correction_method, executed, plan.prompt)
            image, seconds = generate(plan.prompt, current_seed)
            if result.correction_events:
                decision = result.correction_events[-1]
                if decision["prompt"] == plan.prompt and decision.get("trace_id") == plan.audit.get("trace_id"):
                    decision.update({"used_for_generation": True, "generation_attempt": attempt,
                                     "generation_prompt": plan.prompt, "seed": current_seed})
        except Exception as exc:
            if not result.candidates:
                raise
            result.errors.append(f"Attempt {attempt} generation failed: {exc}")
            result.stop_reason = "Generation failed; best existing candidate retained"
            break
        if not verify:
            record(image, seconds, unavailable_report(original, "CV verification disabled"), attempt,
                   current_seed, False)
            result.stop_reason = "Generation only; selected evaluation mode completed without CV"
            if full_workflow:
                continue
            break
        try:
            report = evaluator.evaluate(image, deepcopy(original), prompt)
        except Exception as exc:
            error = f"Attempt {attempt} verification failed: {exc}"
            record(image, seconds, unavailable_report(original, error), attempt, current_seed, False, error)
            result.errors.append(error)
            if not full_workflow:
                result.stop_reason = "Verification failed; saved candidates retained"
                break
            report = result.candidates[-1].report
        else:
            record(image, seconds, report, attempt, current_seed)
        if report.all_passed and not full_workflow:
            result.stop_reason = "All supported constraints passed; unsupported requirements remain unverified"
            break
        if not report.checks and not full_workflow:
            result.stop_reason = "No supported constraints to verify"
            break
        if attempt == budget:
            result.stop_reason = f"Generation budget exhausted ({budget} total)"
            break
        if not correct:
            continue
        anchor = result.candidates[-1] if full_workflow else result.best
        failures = anchor.report.failed_checks()
        if not failures and not full_workflow:
            LOG.info("Qwen not invoked: no confirmed failures remain")
            result.stop_reason = "Only UNKNOWN constraints remain; no confirmed failure to correct"
            break
        try:
            if progress:
                progress({"stage": "correcting", "message": "Refining the prompt with visual verification results"})
            if correction_method == "transformer":
                LOG.info("Dispatching Qwen correction after attempt=%s source_best=%s", attempt, anchor.attempt)
                from .transformer import transformer_plan
                history = [{"attempt": c.attempt, "prompt": c.prompt, "correction": deepcopy(c.correction),
                            "comparison": deepcopy(c.comparison), "verified": c.verified,
                            "targeted_constraints": deepcopy(c.corrections),
                            "correction_source_attempt": c.correction_source_attempt,
                            "constraints": [check.to_dict() for check in c.report.checks]}
                           for c in result.candidates]
                next_plan = transformer_plan(prompt, deepcopy(original), anchor.report, history,
                                             prompt_validator, progress, allow_fallback=False,
                                             review_all=full_workflow)
            else:
                next_plan = plan_correction(prompt, original, failures, prompt_validator)
        except Exception as exc:
            LOG.exception("Correction planning failed requested_method=%s after_attempt=%s", correction_method, attempt)
            if full_workflow:
                reason = f"Correction planning failed after attempt {attempt}: {exc}"
                if failures:
                    from .transformer import safe_scene_plan
                    try:
                        next_plan = safe_scene_plan(prompt, deepcopy(original), anchor.report,
                                                    history, prompt_validator, reason)
                    except Exception as fallback_error:
                        result.errors.append(f"{reason}; safe correction unavailable: {fallback_error}")
                        result.stop_reason = "No valid correction available; saved candidates retained"
                        result.correction_events.append({"after_attempt": attempt, "source_attempt": anchor.attempt,
                            "prompt": None, "used_for_generation": False, "applied": False,
                            "executed_method": "none", "fallback_reason": result.errors[-1]})
                        break
                else:
                    next_plan = CorrectionPlan(plan.prompt, skipped=[reason], reason="Reuse last valid prompt; no confirmed FAIL",
                        audit={"requested_method": correction_method, "method": "direct_fallback",
                               "executed_method": "direct_fallback", "fallback_reason": reason,
                               "fallback_decision": "Reuse last valid prompt; no confirmed FAIL"})
            else:
                result.errors.append(f"Correction stopped: {exc}")
                result.stop_reason = "Correction failed; best candidate retained"
                break
        result.correction_events.append({"after_attempt": attempt, "source_attempt": anchor.attempt,
            "used_for_generation": False,
            "prompt": next_plan.prompt, "applied": bool(next_plan.applied), "targets": deepcopy(next_plan.applied),
            "decision": next_plan.reason, "skipped": list(next_plan.skipped), **deepcopy(next_plan.audit)})
        if not next_plan.applied:
            if full_workflow:
                plan, source_attempt = next_plan, anchor.attempt
                continue
            result.stop_reason = next_plan.reason
            if next_plan.skipped:
                result.stop_reason += ": " + "; ".join(next_plan.skipped)
            break
        plan, source_attempt = next_plan, anchor.attempt
    return result


def unavailable_report(scene: dict, error: str) -> EvaluationReport:
    report = EvaluationReport(warnings=[error])
    for obj in scene.get("objects", []):
        for kind, value in (("presence", "present"), ("count", obj.get("count")), ("color", obj.get("color"))):
            if value is not None:
                report.checks.append(Check(kind, f"{obj['name']} {kind}: {value}",
                                           "Verification unavailable", UNKNOWN, [obj["id"]]))
    for rel in scene.get("relationships", []):
        if rel.get("verifiable"):
            report.checks.append(Check("relation", f"{rel['subject']} {rel['relation']} {rel['object']}",
                "Verification unavailable", UNKNOWN, [rel["subject_id"], rel["object_id"]]))
    report.unverified = list(scene.get("unverified_requirements", []))
    return report
