"""API/queue/runtime/GPU faults and native tokenizer checks; no model inference."""
from copy import deepcopy
import threading
import time
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend import jobs, main, model, runtime
from modules import gpu


@pytest.fixture
def client():
    with TestClient(app) as c: yield c


def test_health_is_lazy_and_versions_agree(client):
    response=client.get("/health")
    assert response.status_code==200
    data=response.json()
    assert data["api_contract"]==runtime.API_CONTRACT and not data["restart_required"]
    assert model._pipeline is None and data["model_loaded"] is False


@pytest.mark.parametrize("body",[{"prompt":" "},{"prompt":"x","width":513},
                                 {"prompt":"x","seed":-1},{"prompt":"x","num_inference_steps":0},
                                 {"prompt":"x","guidance_scale":float("inf")},
                                 {"prompt":"x","unknown_option":1}])
def test_request_validation_does_not_enqueue(client,monkeypatch,body):
    calls=[];monkeypatch.setattr(main,"submit",lambda *a,**k:calls.append(a))
    # JSON cannot encode infinity: exercise the explicit non-finite JSON string.
    response=client.post("/jobs",content='{"prompt":"x","guidance_scale":1e999}' if body.get("guidance_scale")==float("inf") else __import__("json").dumps(body),headers={"Content-Type":"application/json"})
    assert response.status_code==422 and not calls


def test_one_public_workflow_acknowledged(client,monkeypatch):
    seen=[]
    monkeypatch.setattr(main,"submit",lambda settings,verify: seen.append((settings,verify)) or "audit-job")
    response=client.post("/jobs",json={"prompt":"A red cup.","correction_method":"rule_based","evaluation_mode":"direct"})
    assert response.status_code==202 and response.json()["requested_correction_method"]=="transformer"
    assert seen[0][0]["correction_method"]=="transformer" and seen[0][0]["evaluation_mode"] is None


def test_contract_mismatch_rejected(client):
    assert client.get("/health",headers={"X-Studio-Contract":"old"}).status_code==409


def test_stale_backend_rejected_before_enqueue(client,monkeypatch):
    monkeypatch.setattr(runtime,"source_fingerprint",lambda:"changed")
    response=client.post("/jobs",json={"prompt":"A cup."})
    assert response.status_code==409 and "restart" in response.json()["detail"].lower()


def test_fingerprint_covers_generation_validation_and_cv():
    assert {"modules/NLP/output.py","backend/generator.py","modules/gpu.py","modules/CV/evaluator.py"} <= set(runtime._SOURCES)


def test_unknown_job_and_static_assets(client):
    assert client.get("/jobs/nonexistent").status_code==404
    for path in ["/","/static/script.js","/static/style.css"]:
        response=client.get(path);assert response.status_code==200
        assert response.headers["cache-control"]=="no-store"


def terminal(jid):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        state=jobs.snapshot(jid)
        if state["status"] in {"completed","failed"}:return state
        time.sleep(.01)
    raise AssertionError("Job never reached terminal state")


def test_job_lifecycle_snapshot_and_repeated_requests(monkeypatch):
    monkeypatch.setattr(jobs,"_jobs",{})
    def work(**kwargs):
        kwargs["progress"]({"stage":"verifying","message":"audit stub"})
        return {"original_prompt":kwargs["prompt"],"attempts":[]}
    monkeypatch.setattr(jobs,"generate_and_verify",work)
    for prompt in ["A red cup.","A blue book."]:
        jid=jobs.submit({"prompt":prompt},True);state=terminal(jid)
        assert state["status"]=="completed" and state["result"]["original_prompt"]==prompt
        state["result"]["original_prompt"]="mutated"
        assert jobs.snapshot(jid)["result"]["original_prompt"]==prompt


def test_job_error_not_reported_as_success(monkeypatch):
    monkeypatch.setattr(jobs,"_jobs",{})
    def fail(**kwargs):raise gpu.GPUError("injected device-not-ready")
    monkeypatch.setattr(jobs,"generate_and_verify",fail)
    state=terminal(jobs.submit({"prompt":"A cup."},True))
    assert state["status"]=="failed" and state["error"]["code"]=="gpu_error"
    assert "result" not in state


def test_queue_full_retains_active_jobs(monkeypatch):
    active={str(i):{"status":"running"} for i in range(jobs.MAX_JOBS)}
    monkeypatch.setattr(jobs,"_jobs",active)
    with pytest.raises(ValueError,match="full"):jobs.submit({"prompt":"A cup."},True)
    assert len(active)==jobs.MAX_JOBS


def test_gpu_lock_serializes_and_recovers_after_fault(monkeypatch):
    monkeypatch.setattr(gpu,"clear_cuda_cache",lambda:None)
    state={"active":0,"max":0};errors=[]
    @gpu.gpu_operation("audit")
    def operation(fail=False):
        state["active"]+=1;state["max"]=max(state["max"],state["active"])
        try:
            time.sleep(.01)
            if fail:raise RuntimeError("injected device not ready")
        finally:state["active"]-=1
    def call(fail):
        try:operation(fail)
        except RuntimeError as exc:errors.append(str(exc))
    threads=[threading.Thread(target=call,args=(flag,)) for flag in [True,False]]
    for thread in threads:thread.start()
    for thread in threads:thread.join()
    operation()
    assert state["max"]==1 and errors==["injected device not ready"] and gpu._local.depth==0


def test_oom_is_explicit_and_depth_recovers(monkeypatch):
    import torch
    monkeypatch.setattr(gpu,"clear_cuda_cache",lambda:None)
    @gpu.gpu_operation("audit")
    def fail():raise torch.cuda.OutOfMemoryError("injected, no real allocation")
    with pytest.raises(gpu.GPUError,match="out of memory"):fail()
    assert gpu._local.depth==0


def test_native_sdxl_tokenizers_positive_negative_limits():
    from backend.correction_preview import validate_preview_prompt
    from backend.prompt_limits import PromptLimitError
    counts=validate_preview_prompt("A red cup.","blurry, watermark")
    assert len(counts)==4 and {c["limit"] for c in counts}=={77}
    with pytest.raises(PromptLimitError) as exc:validate_preview_prompt("A red cup.","blurry "*100)
    assert any(c["field"]=="negative_prompt" and c["tokens"]>c["limit"] for c in exc.value.counts)
    assert model._pipeline is None
