"""Real cached CV inference against independent pre-inference annotations."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",required=True);ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    from PIL import Image,ImageDraw
    from modules.CV.evaluator import ImageEvaluator,annotate
    from modules.CV.detector import iou
    cases=json.loads(Path(__file__).with_name("cv_cases.json").read_text())
    reference=ROOT/"outputs/audit/controlled-reference.png"
    if not reference.exists():
        image=Image.new("RGB",(480,260),"white");draw=ImageDraw.Draw(image)
        for box in cases[-1]["boxes"]["circle"]: draw.ellipse(box,fill=(220,30,30))
        draw.rectangle(cases[-1]["boxes"]["rectangle"][0],fill=(30,180,40));image.save(reference)
    evaluator=ImageEvaluator()
    rows=json.loads(Path(args.out).read_text()) if args.resume and Path(args.out).exists() else []
    for case in cases:
        if any(r["id"]==case["id"] for r in rows):continue
        names=list(case["counts"]);a,b=names
        prompt=f"Two red {a}s left of a green {b}."
        scene=dict(objects=[dict(id=1,name=a,count=2,color="red",attributes=["red"]),
                            dict(id=2,name=b,count=1,color="green",attributes=["green"])],
                   relationships=[dict(subject=a,relation="left of",object=b,type="left_of",subject_id=1,object_id=2,verifiable=True)],
                   context=[],refined_prompt=prompt)
        row={"id":case["id"],"path":case["path"],"gold":case,"scene":scene,"prompt":prompt};start=time.perf_counter()
        try:
            with Image.open(ROOT/case["path"]) as stored: image=stored.convert("RGB")
            report=evaluator.evaluate(image,scene,prompt)
            row["report"]=report.to_dict()
            confident=[d for d in report.detections if d.score>=evaluator.confident_threshold and not d.uncertain]
            row["detected_counts"]={name:sum(d.label==name for d in confident) for name in names}
            row["exact_count_accuracy"]=sum(row["detected_counts"][n]==case["counts"][n] for n in names)/len(names)
            row["localization"]={}
            for name in names:
                matches=[];used=set()
                for box in case["boxes"][name]:
                    choices=[(iou(box,d.box),i) for i,d in enumerate(confident) if d.label==name and i not in used]
                    overlap,index=max(choices,default=(0,None));matches.append(overlap)
                    if overlap>=0.5:used.add(index)
                row["localization"][name]=matches
            annotate(image,report.detections).save(ROOT/f"outputs/audit/cv-{case['id']}-overlay.png")
            row["status"]="executed"
        except Exception as exc:
            row.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        row["seconds"]=round(time.perf_counter()-start,3);rows.append(row)
        Path(args.out).write_text(json.dumps(rows,indent=2),encoding="utf-8")
        print(case["id"],row["status"],row.get("detected_counts",row.get("error")),row["seconds"],flush=True)
    evaluator.unload()


if __name__=="__main__":main()
