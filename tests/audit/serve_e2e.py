"""Run the real app with transparent audit tracing; submit the one job in the GUI.

Writes checkpoints/results after each stage. Create outputs/audit/stop-server.flag
to stop this audit-owned server. Create control.flag after completion for one
matched-seed control image (only if a changed second prompt actually exists).
No production route, generation setting, score or model is replaced.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/audit'
WRITE_LOCK=threading.RLock()


def save(name,data):
    with WRITE_LOCK:
        path=OUT/name;temp=path.with_suffix(path.suffix+'.tmp')
        temp.write_text(json.dumps(data,indent=2),encoding='utf-8');temp.replace(path)


def main():
    import uvicorn
    from backend import main as api,jobs,generator,pipeline
    from modules.feedback.transformer import _engine
    from PIL import Image
    trace={"pid":os.getpid(),"sdxl_calls":[],"cv_calls":[],"requests":[]}
    original_submit=api.submit;original_load=generator.load_pipeline
    original_evaluate=pipeline._Evaluator.evaluate
    def persist():save('e2e-trace.json',trace)
    def submit(settings,verify,**kwargs):
        jid=original_submit(settings,verify,**kwargs)
        trace['requests'].append(dict(job_id=jid,settings=deepcopy(settings),verify=verify,time=time.time()))
        persist();return jid
    api.submit=submit
    installed=set()
    def load():
        pipe=original_load();kind=type(pipe)
        if kind not in installed:
            original_call=kind.__call__
            def call(self,*args,**kwargs):
                entry={k:kwargs.get(k) for k in ('prompt','negative_prompt','num_inference_steps','guidance_scale','width','height')}
                entry.update(seed=kwargs['generator'].initial_seed(),generator_device=str(kwargs['generator'].device),
                             pipeline_identity=id(self),scheduler=type(self.scheduler).__name__,started=time.time())
                trace['sdxl_calls'].append(entry);persist()
                try:
                    result=original_call(self,*args,**kwargs);entry['status']='completed';return result
                except Exception as exc:entry.update(status='failed',error=str(exc));raise
                finally:entry['finished']=time.time();persist()
            kind.__call__=call;installed.add(kind)
        return pipe
    generator.load_pipeline=load
    def evaluate(self,image,scene,prompt):
        report=original_evaluate(self,image,scene,prompt)
        entry=dict(prompt=prompt,scene=deepcopy(scene),report=report.to_dict(),models={})
        for name,part in [('detector',self.engine.detector),('similarity',self.engine.similarity)]:
            model=getattr(part,'_model',None)
            entry['models'][name]=dict(identity=id(model),devices=sorted({str(p.device) for p in model.parameters()}) if model else [])
        trace['cv_calls'].append(entry);persist();return report
    pipeline._Evaluator.evaluate=evaluate
    server=uvicorn.Server(uvicorn.Config(api.app,host='127.0.0.1',port=8000,workers=1,log_level='info'))
    def monitor():
        previous={};controls=set()
        while not server.should_exit:
            if server.started:save('server-ready.json',dict(pid=os.getpid(),url='http://127.0.0.1:8000',time=time.time()))
            if (OUT/'stop-server.flag').exists():server.should_exit=True;return
            for request in list(trace['requests']):
                jid=request['job_id'];state=jobs.snapshot(jid)
                if not state:continue
                marker=tuple(state.get(k) for k in ('status','stage','attempt','step'))
                if marker!=previous.get(jid):
                    save('e2e-state.json',state);previous[jid]=marker
                if state['status']=='completed':
                    save('e2e-result.json',state['result'])
                    trace['qwen_devices']=sorted({str(p.device) for p in _engine._model.parameters()}) if _engine._model else []
                    persist()
                    if (OUT/'control.flag').exists() and jid not in controls:
                        controls.add(jid)
                        result=state['result'];attempts=result['attempts'];config=result['generation_config']
                        if len(attempts)<2 or attempts[0]['prompt']==attempts[1]['prompt']:
                            save('control-result.json',dict(skipped=True,reason='Second candidate already reuses the first prompt; no extra matched-prompt image needed'))
                            continue
                        control={"prompt":attempts[0]['prompt'],"seed":attempts[1]['seed'],"comparison_attempt":2}
                        save('control-result.json',control)
                        try:
                            info=generator.generate_image(control['prompt'],config['negative_prompt'],config['steps'],config['guidance_scale'],control['seed'],config['width'],config['height'])
                            with Image.open(Path(generator.OUTPUT_DIR)/info['filename']) as stored:image=stored.convert('RGB')
                            report=pipeline._evaluator.evaluate(image,deepcopy(result['scene']),result['original_prompt'])
                            control.update(metadata=info,report=report.to_dict(),image_url='/outputs/'+info['filename'])
                        except Exception as exc:control['error']=str(exc)
                        save('control-result.json',control)
                elif state['status']=='failed':save('e2e-failure.json',state)
            time.sleep(1)
    threading.Thread(target=monitor,daemon=True).start()
    persist();server.run()


if __name__=='__main__':main()
