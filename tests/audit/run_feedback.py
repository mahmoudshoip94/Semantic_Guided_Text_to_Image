"""Actual Qwen optimization/correction from saved independently verified CV failures."""
from copy import deepcopy
import json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='outputs/audit/feedback-real.json');args=ap.parse_args()
    from backend.correction_preview import SavedVerificationEvidence,validate_preview_prompt
    from modules.feedback.transformer import transformer_plan
    from modules.NLP.qwen import understand_prompt
    record=json.loads((ROOT/'outputs/audit/cv-real.json').read_text())[0]
    prompt=record['prompt'];gold=record['scene'];evidence=SavedVerificationEvidence(record['report'],gold)
    out=ROOT/args.out;data=dict(original_prompt=prompt,validated_gold_scene=gold,actual_cv_report=record['report'])
    def save():out.write_text(json.dumps(data,indent=2),encoding='utf-8')
    start=time.perf_counter()
    try:data['understanding']=understand_prompt(prompt)
    except Exception as exc:data['understanding_error']=str(exc);data['understanding_diagnostics']=getattr(exc,'scene',None)
    save()
    for label,report,history in [('initial',None,[]),('correction',evidence,[dict(prompt=prompt,correction={},constraints=record['report']['checks'])])]:
        try:
            plan=transformer_plan(prompt,deepcopy(gold),report,history,validate_preview_prompt,initial=label=='initial')
            data[label]=dict(prompt=plan.prompt,applied=plan.applied,notes=plan.skipped,reason=plan.reason,token_counts=plan.token_counts,audit=plan.audit)
            if label=='correction':assert plan.prompt!=prompt and plan.applied
            print(label,plan.audit.get('executed_method'),plan.prompt,flush=True)
        except Exception as exc:data[label]=dict(error=str(exc),diagnostics=getattr(exc,'scene',None))
        save()
    data['seconds']=round(time.perf_counter()-start,3);save()

if __name__=='__main__':main()
