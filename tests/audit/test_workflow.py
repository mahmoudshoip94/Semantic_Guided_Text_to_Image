"""Current three-candidate contract and fault injection; weights are never loaded."""
from copy import deepcopy
from PIL import Image
import pytest

from modules.CV.output import Check, EvaluationReport, PASS, FAIL
from modules.feedback.correction import CorrectionPlan
from modules.feedback.loop import run_variant

PROMPT="Two red cups left of a blue book."


@pytest.fixture
def scene():
    return dict(objects=[dict(id=1,name="cup",count=2,color="red",attributes=["red"]),
                         dict(id=2,name="book",count=1,color="blue",attributes=["blue"])],
                relationships=[dict(subject="cup",relation="left of",object="book",type="left_of",
                                    subject_id=1,object_id=2,verifiable=True)],
                context=[],refined_prompt=PROMPT,original_prompt=PROMPT)


def install_planner(monkeypatch, crash=False):
    calls=[]
    def plan(original,scene,report,history,validator,progress=None,**kwargs):
        calls.append(deepcopy(dict(scene=scene,report=report.to_dict() if report else None,history=history)))
        if report and crash: raise RuntimeError("injected correction failure")
        text=["Exactly two red cups to the left of one blue book.",
              "A single blue book is right of two red cups.",
              "Red cups: quantity two. Blue book: quantity one, right of the cups."][len(history)]
        return CorrectionPlan(text,applied=[{"kind":"scene_graph"}],audit={"executed_method":"transformer",
                              "method":"transformer","validated_prompt":text,"trace_id":str(len(history))})
    monkeypatch.setattr("modules.feedback.transformer.transformer_plan",plan)
    return calls


class Evaluator:
    def __init__(self,status=FAIL,crash_on=0): self.inputs=[];self.status=status;self.crash_on=crash_on
    def evaluate(self,image,scene,prompt):
        self.inputs.append((deepcopy(scene),prompt))
        scene["objects"][0]["count"]=999 # Must never mutate immutable saved requirements.
        if len(self.inputs)==self.crash_on: raise RuntimeError("injected CV failure")
        return EvaluationReport(checks=[Check("count","cup count = 2","1 confident" if self.status==FAIL else "2 confident",self.status,[1])])


def generate_log():
    calls=[]
    def generate(text,seed): calls.append((text,seed));return Image.new("RGB",(64,64)),0.1
    return calls,generate


def test_three_sequential_attempts_preserve_original(scene,monkeypatch):
    before=deepcopy(scene);plans=install_planner(monkeypatch);calls,generate=generate_log();evaluator=Evaluator()
    result=run_variant("D",PROMPT,scene,generate,evaluator,seed=42,prompt_validator=lambda p:[],full_workflow=True)
    assert [c.seed for c in result.candidates]==[42,43,44]
    assert len(evaluator.inputs)==3 and scene==before
    assert all(graph==before and text==PROMPT for graph,text in evaluator.inputs)
    assert [p for p,_ in calls]==[c.prompt for c in result.candidates]
    assert calls[0][0]!=PROMPT and len(set(p for p,_ in calls))==3
    assert plans[1]["report"]["checks"][0]["observed"]=="1 confident"
    assert plans[2]["history"][0]["prompt"]==calls[0][0]


def test_three_attempts_even_when_all_checks_pass(scene,monkeypatch):
    install_planner(monkeypatch);calls,generate=generate_log();evaluator=Evaluator(PASS)
    result=run_variant("D",PROMPT,scene,generate,evaluator,prompt_validator=lambda p:[],full_workflow=True)
    assert len(calls)==len(evaluator.inputs)==len(result.candidates)==3
    assert result.best.attempt==1 # Exact ranking tie retains earliest image.


def test_correction_crash_uses_distinct_audited_graph_renderings(scene,monkeypatch):
    install_planner(monkeypatch,crash=True);calls,generate=generate_log();evaluator=Evaluator()
    result=run_variant("D",PROMPT,scene,generate,evaluator,prompt_validator=lambda p:[],full_workflow=True)
    assert len(result.candidates)==3 and len(set(p for p,_ in calls))==3
    assert all(c.correction.get("fallback_reason") for c in result.candidates[1:])


def test_cv_exception_preserves_saved_image_and_continues(scene,monkeypatch):
    install_planner(monkeypatch);calls,generate=generate_log();evaluator=Evaluator(crash_on=1)
    result=run_variant("D",PROMPT,scene,generate,evaluator,prompt_validator=lambda p:[],full_workflow=True)
    assert len(result.candidates)==3 and len(evaluator.inputs)==3
    assert not result.candidates[0].verified and result.candidates[0].error
    assert result.best.verified and result.errors


def test_generation_exception_returns_partial_candidates(scene,monkeypatch):
    install_planner(monkeypatch);calls,generate=generate_log()
    def broken(text,seed):
        if seed==43: raise RuntimeError("injected generation failure")
        return generate(text,seed)
    result=run_variant("D",PROMPT,scene,broken,Evaluator(),prompt_validator=lambda p:[],full_workflow=True)
    assert len(result.candidates)==1 and "generation failed" in result.errors[0]


def test_no_safe_correction_retains_prior_candidate(scene,monkeypatch):
    install_planner(monkeypatch,crash=True);calls,generate=generate_log()
    def no_safe(*args,**kwargs): raise ValueError("No distinct rendering fits token limits")
    monkeypatch.setattr("modules.feedback.transformer.safe_scene_plan",no_safe)
    result=run_variant("D",PROMPT,scene,generate,Evaluator(),prompt_validator=lambda p:[],full_workflow=True)
    assert len(result.candidates)==1 and result.errors
    assert "correction" in result.stop_reason.lower()


def test_score_and_verified_selection(scene,monkeypatch):
    install_planner(monkeypatch);calls,generate=generate_log()
    class Improving(Evaluator):
        def evaluate(self,image,scene,prompt):
            self.status=PASS if len(self.inputs)==1 else FAIL
            return super().evaluate(image,scene,prompt)
    result=run_variant("D",PROMPT,scene,generate,Improving(),prompt_validator=lambda p:[],full_workflow=True)
    assert result.best.attempt==2 and result.best.report.score==1
