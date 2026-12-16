"""Mandatory meaningful correction and model-request construction; no inference."""
from copy import deepcopy
from modules.CV.output import Check,EvaluationReport,FAIL
from modules.feedback.transformer import _compact_input,_prompt_request,transformer_plan,_engine

PROMPT='Two red apples left of a green bottle.'
SCENE=dict(objects=[dict(id=1,name='apple',count=2,color='red',attributes=['red']),
                    dict(id=2,name='bottle',count=1,color='green',attributes=['green'])],
           relationships=[dict(subject='apple',relation='left of',object='bottle',type='left_of',subject_id=1,object_id=2,verifiable=True)],context=[],refined_prompt=PROMPT)
REPORT=EvaluationReport(checks=[Check('relation','apple left of bottle','0/2 instance pairs agree, 2 contradict',FAIL,[1,2])])
HISTORY=[dict(prompt=PROMPT,correction={},constraints=[c.to_dict() for c in REPORT.checks])]


def test_plain_correction_request_preserves_all_evidence():
    payload=_compact_input(PROMPT,SCENE,REPORT,HISTORY);payload.update(task='visual_correction',previous_prompt=PROMPT)
    text=_prompt_request(payload)
    assert isinstance(text,str) and not text.startswith('{')
    assert 'two red apples' in text and 'one green bottle' in text
    assert 'Required: apple left of bottle' in text and '0/2 instance pairs agree, 2 contradict' in text
    assert 'Previous generation prompt: '+PROMPT in text
    assert 'Previously unsuccessful prompt: '+PROMPT in text


def test_duplicate_then_cosmetic_outputs_retry_and_use_new_audited_fallback(monkeypatch):
    calls=[]
    def propose(payload,audit,**kwargs):
        calls.append(payload);audit.update(termination_reason='eos',decoded_response=PROMPT)
        return PROMPT if len(calls)==1 else 'Two red apples are placed to the left of a green bottle.'
    monkeypatch.setattr(_engine,'propose',propose)
    before=deepcopy(SCENE)
    plan=transformer_plan(PROMPT,SCENE,REPORT,HISTORY,lambda text:[])
    assert len(calls)==2 and 'Previous rejection:' in calls[1]
    assert plan.prompt!=PROMPT and plan.applied and SCENE==before
    assert plan.audit['executed_method']=='scene_graph_fallback' and plan.audit['fallback_reason']
    assert all(a['status']=='rejected' for a in plan.audit['attempts'])
