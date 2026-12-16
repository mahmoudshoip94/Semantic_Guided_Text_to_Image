"""Four bounded real prompts to distinguish model/decoding failure from schema overload."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from modules.feedback.transformer import _engine

cases=[
 ("plain", "Answer the user's question accurately in one short sentence.",{"question":"What is the color of the bottle in: A green bottle?"}),
 ("small_json", 'Extract the scene. Return JSON only: {"objects":[{"name":"noun","count":1,"color":null}]}. Include only objects actually mentioned.', {"scene":"A green bottle."}),
 ("compact_single", 'Extract the scene as JSON only. objects are [singular noun, count, color]. relationships are [subject index, relation, object index]. Indices start at 0. context is a list of setting strings. Use empty lists when absent. Do not invent facts.', {"scene":"A green bottle.","format":{"objects":[],"relationships":[],"context":[]}}),
 ("compact_relation", 'Extract the scene as JSON only. objects are [singular noun, count, color]. relationships are [subject index, relation, object index]. Indices start at 0. X left of Y means [X,"left_of",Y]. context is a list of setting strings. Use empty lists when absent. Do not invent facts.', {"scene":"Two red cups left of a blue book.","format":{"objects":[],"relationships":[],"context":[]}})
]
rows=[]
for label,system,payload in cases:
 audit={"trace_id":label};start=time.perf_counter()
 try:
  response=_engine.propose(payload,audit,system_prompt=system,max_new_tokens=256)
  row=dict(label=label,response=response,audit=audit,seconds=time.perf_counter()-start)
 except Exception as exc:row=dict(label=label,error=str(exc),audit=audit,seconds=time.perf_counter()-start)
 rows.append(row);(ROOT/'outputs/audit/qwen-schema-probes.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print(label,row.get('response',row.get('error')),flush=True)
