"""
WeldEyes compile service: YOLO .pt  ->  Hailo-8L .hef  (Hailo DFC 3.34.0, x86 server)

Endpoints (all except /api/health need header  X-API-Key: <key>):
  GET  /api/health                 -> {"ok": true}
  POST /api/compile   (file=.pt)   -> {"task_id", "status": "queued", "position"}
  GET  /api/status/{task_id}       -> {"status", "stage", ...}   status: queued | processing | completed | failed: <reason>
  GET  /api/download/{task_id}     -> best_welding_model.hef of THAT task (409 until completed)

Fixes vs. the August version:
  * the uploaded model is the one that gets compiled (old script always compiled a fixed Aug-5 .pt)
  * every job has its own folder, so download returns that job's .hef
  * API key required (constant-time compare); service refuses to start without one
  * job status is stored on disk, so it survives a container restart
  * one compile at a time (4-core / 8 GB server), small queue limit, upload size + type check
  * compile log + error tail returned in /api/status so failures are visible
  * /docs, /redoc, /openapi.json disabled
"""
import hmac
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

# ---------------------------------------------------------------- config ---
API_KEY = os.environ.get("WELD_API_KEY", "").strip()
if len(API_KEY) < 32:
    raise RuntimeError("WELD_API_KEY is missing or shorter than 32 characters - refusing to start.")

JOBS_DIR = os.environ.get("WELD_JOBS_DIR", "/app/jobs")
SCRIPT = os.environ.get("WELD_COMPILE_SCRIPT", "/app/compile_script.sh")
MAX_UPLOAD_MB = int(os.environ.get("WELD_MAX_UPLOAD_MB", "50"))
MAX_PENDING = int(os.environ.get("WELD_MAX_PENDING", "3"))
COMPILE_TIMEOUT_S = int(os.environ.get("WELD_COMPILE_TIMEOUT_S", "3600"))
KEEP_DAYS = int(os.environ.get("WELD_KEEP_DAYS", "7"))
HEF_NAME = "best_welding_model.hef"

os.makedirs(JOBS_DIR, exist_ok=True)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
job_queue: "queue.Queue[str]" = queue.Queue()
state_lock = threading.Lock()
STAGE_RE = re.compile(r"^Step (\d): (.+?)\.*$")


# --------------------------------------------------------------- helpers ---
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _job_dir(task_id: str) -> str:
    return os.path.join(JOBS_DIR, task_id)


def _valid_task_id(task_id: str) -> bool:
    try:
        return str(uuid.UUID(task_id)) == task_id
    except ValueError:
        return False


def _read_status(task_id: str):
    try:
        with open(os.path.join(_job_dir(task_id), "status.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_status(task_id: str, **fields) -> dict:
    with state_lock:
        st = _read_status(task_id) or {"task_id": task_id, "created": _now()}
        st.update(fields)
        st["updated"] = _now()
        path = os.path.join(_job_dir(task_id), "status.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, path)
        return st


def _log_tail(path: str, n: int = 15) -> str:
    try:
        with open(path, errors="replace") as f:
            lines = [l for l in f if "NNPACK" not in l]
        return "".join(lines[-n:])[-3000:]
    except OSError:
        return ""


def require_key(x_api_key: str = Header(default="")):
    if not hmac.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


# ---------------------------------------------------------------- worker ---
def _run_job(task_id: str):
    d = _job_dir(task_id)
    log_path = os.path.join(d, "compile.log")
    timed_out = threading.Event()
    _write_status(task_id, status="processing", stage="starting", started=_now())
    try:
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                ["bash", SCRIPT, os.path.join(d, "upload.pt"), d],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1,
            )

            def _kill():
                timed_out.set()
                proc.kill()

            timer = threading.Timer(COMPILE_TIMEOUT_S, _kill)
            timer.start()
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    m = STAGE_RE.match(line.strip())
                    if m:
                        _write_status(task_id, stage=f"step {m.group(1)}/4: {m.group(2)}")
                rc = proc.wait()
            finally:
                timer.cancel()

        hef = os.path.join(d, HEF_NAME)
        if rc == 0 and os.path.isfile(hef) and os.path.getsize(hef) > 0:
            _write_status(task_id, status="completed", stage="done", finished=_now(),
                          hef_bytes=os.path.getsize(hef))
        else:
            reason = f"timed out after {COMPILE_TIMEOUT_S}s" if timed_out.is_set() else f"compile script exit code {rc}"
            _write_status(task_id, status=f"failed: {reason}", stage="error", finished=_now(),
                          log_tail=_log_tail(log_path))
    except Exception as e:  # never let the worker thread die
        _write_status(task_id, status=f"failed: {e}", stage="error", finished=_now(),
                      log_tail=_log_tail(log_path))


def _worker():
    while True:
        task_id = job_queue.get()
        try:
            _run_job(task_id)
        finally:
            job_queue.task_done()


def _cleanup_old_jobs():
    cutoff = time.time() - KEEP_DAYS * 86400
    for name in os.listdir(JOBS_DIR):
        d = _job_dir(name)
        if not (_valid_task_id(name) and os.path.isdir(d)):
            continue
        st = (_read_status(name) or {}).get("status", "")
        if st not in ("queued", "processing") and os.path.getmtime(d) < cutoff:
            shutil.rmtree(d, ignore_errors=True)


def _recover_after_restart():
    pending = []
    for name in os.listdir(JOBS_DIR):
        if not (_valid_task_id(name) and os.path.isdir(_job_dir(name))):
            continue
        st = _read_status(name) or {}
        if st.get("status") == "processing":
            _write_status(name, status="failed: server restarted during compilation", stage="error")
        elif st.get("status") == "queued":
            pending.append((st.get("created", ""), name))
    for _, name in sorted(pending):
        job_queue.put(name)


_recover_after_restart()
_cleanup_old_jobs()
threading.Thread(target=_worker, daemon=True, name="compile-worker").start()


# ------------------------------------------------------------- endpoints ---
@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/compile", dependencies=[Depends(require_key)])
async def start_compilation(file: UploadFile = File(...)):
    if job_queue.qsize() >= MAX_PENDING:
        raise HTTPException(status_code=429, detail="compile queue is full, try again later")

    task_id = str(uuid.uuid4())
    d = _job_dir(task_id)
    os.makedirs(d)
    pt_path = os.path.join(d, "upload.pt")
    limit = MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    try:
        with open(pt_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f"file larger than {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        with open(pt_path, "rb") as f:
            if f.read(4) != b"PK\x03\x04":  # torch.save() files are zip archives
                raise HTTPException(status_code=400, detail="uploaded file is not a PyTorch .pt model")
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise

    _write_status(task_id, status="queued", stage="waiting in queue", upload_bytes=size)
    job_queue.put(task_id)
    _cleanup_old_jobs()
    return {"task_id": task_id, "status": "queued", "position": job_queue.qsize()}


@app.get("/api/status/{task_id}", dependencies=[Depends(require_key)])
def check_status(task_id: str):
    st = _read_status(task_id) if _valid_task_id(task_id) else None
    if st is None:
        raise HTTPException(status_code=404, detail="unknown task")
    return st


@app.get("/api/download/{task_id}", dependencies=[Depends(require_key)])
def download_hef(task_id: str):
    st = _read_status(task_id) if _valid_task_id(task_id) else None
    if st is None:
        raise HTTPException(status_code=404, detail="unknown task")
    if st.get("status") != "completed":
        raise HTTPException(status_code=409, detail=f"task not completed ({st.get('status')})")
    return FileResponse(os.path.join(_job_dir(task_id), HEF_NAME),
                        filename=HEF_NAME, media_type="application/octet-stream")
