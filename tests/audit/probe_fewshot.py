"""Bounded paired-example diagnostic; production understanding unchanged until evidence."""
import json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from modules.feedback.transformer import _engine
from modules.NLP.qwen import normalize_graph

def obj(i,n,c,color):return dict(id=i,name=n,count=c,color=color,attributes=[color])
examples=[]
for text,graph in [
 ("Two black cats above a white box.",dict(objects=[obj(1,"cat",2,"black"),obj(2,"box",1,"white")],relationships=[dict(subject_id=1,object_id=2,type="above")],context=[])),
 ("A yellow kite.",dict(objects=[obj(1,"kite",1,"yellow")],relationships=[],context=[]))]:
 examples.extend([dict(role="user",content=json.dumps({"scene_text":text})),dict(role="assistant",content=json.dumps(graph,separators=(",",":")))])
system="Extract the user's scene into JSON, following the examples exactly. Preserve all objects, counts, colors and relation directions. Invent no facts. Use singular names without colors. Settings go in context. Return only JSON."
cases=["A green bottle.","Exactly two red cups are positioned to the left of a blue book.","Two red apples to the left of a green bottle on a wooden table.","A red car is left of a blue car."]
rows=[]
for text in cases:
 audit={"trace_id":"fewshot"};row=dict(prompt=text);start=time.perf_counter()
 try:
  response=_engine.propose({"scene_text":text},audit,system_prompt=system,max_new_tokens=768,examples=examples)
  row['response']=response;row['scene']=normalize_graph(json.loads(response),text);row['valid']=True
 except Exception as exc:row.update(valid=False,error=str(exc),errors=getattr(exc,'errors',[]))
 row.update(audit=audit,seconds=time.perf_counter()-start);rows.append(row)
 (ROOT/'outputs/audit/qwen-fewshot-probes.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print(text,row['valid'],row.get('response',row.get('error')),flush=True)
