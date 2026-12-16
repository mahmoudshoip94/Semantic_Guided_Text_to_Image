"""Run one bounded audit stage, persisting resource samples and exit status.

python tests/audit/run_stage.py LABEL --kind qwen --timeout 1200 -- COMMAND ...
No model downloads, system settings changes, or unrelated process termination.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "audit"


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")]


def resources():
    m = MemoryStatus()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise ctypes.WinError()
    result = {"timestamp": time.time(), "available_ram_gib": round(m.avail_phys / 2**30, 3),
              "available_commit_gib": round(m.avail_page / 2**30, 3), "ram_load_percent": m.load}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True)
        used, total = map(int, gpu.stdout.strip().splitlines()[0].split(","))
        result.update(vram_used_mib=used, vram_total_mib=total)
    except Exception as exc:
        result["gpu_error"] = str(exc)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--kind", choices=["light", "qwen", "cv", "sdxl"], default="light")
    ap.add_argument("--timeout", type=int, default=1200)
    # Split explicitly so flags preceding -- belong to this runner.
    import sys
    split = sys.argv.index("--")
    args = ap.parse_args(sys.argv[1:split])
    command = sys.argv[split+1:]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"label": args.label, "command": command, "kind": args.kind,
               "started": time.time(), "status": "preflight", "samples": []}
    path = OUT / f"{args.label}-stage.json"
    def save():
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    first = resources()
    summary["samples"].append(first)
    # Leave headroom for imports, model loading and Windows/editor operation.
    ram, commit = {"light": (0.5, 1), "qwen": (4, 5), "cv": (3, 4), "sdxl": (6, 10)}[args.kind]
    if first["available_ram_gib"] < ram or first["available_commit_gib"] < commit:
        summary.update(status="blocked", reason=f"Need {ram} GiB available RAM and {commit} GiB commit headroom")
        save()
        print(summary["reason"], first, flush=True)
        raise SystemExit(3)
    with (OUT / f"{args.label}.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        summary.update(pid=child.pid, status="running")
        save()
        while child.poll() is None:
            time.sleep(5)
            sample = resources()
            summary["samples"].append(sample)
            reason = None
            if time.time() - summary["started"] > args.timeout:
                reason = "Stage exceeded bounded wall-clock timeout"
            if sample["available_ram_gib"] < 0.7 and sample["available_commit_gib"] < 1.5:
                reason = "Low RAM and commit headroom; stopped audit-owned process tree"
            if reason:
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
                child.wait(timeout=20)
                summary.update(status="aborted", reason=reason)
                break
            save()
        summary.update(exit_code=child.returncode, finished=time.time())
        if summary["status"] == "running":
            summary["status"] = "completed" if child.returncode == 0 else "failed"
        save()
        print(summary["status"], "exit", child.returncode, "seconds", round(summary["finished"]-summary["started"], 1), flush=True)


if __name__ == "__main__":
    main()
