# 04_rl-agent/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
from pathlib import Path
import os, json, threading, time
from train_rl import run_training

app = FastAPI(title="RL Agent", version="1.1.0")

FEEDBACK_FILE = os.getenv("FEEDBACK_FILE", "/app/feedback.json")
POLICY_WEIGHTS = os.getenv("POLICY_WEIGHTS", "/app/policy_value.pt")
TRAIN_THRESHOLD = int(os.getenv("TRAIN_THRESHOLD", "10"))
MIN_TRAIN_INTERVAL_SEC = int(os.getenv("MIN_TRAIN_INTERVAL_SEC", "60"))

_feedback_since_last = 0
_is_training = False
_last_train_ts = 0.0
_lock = threading.Lock()

class FeedbackBatch(BaseModel):
    prompt: str
    responses: List[Dict[str, Any]]
    selected_index: int

def _ensure_file():
    Path(FEEDBACK_FILE).parent.mkdir(parents=True, exist_ok=True)
    if not Path(FEEDBACK_FILE).exists():
        Path(FEEDBACK_FILE).write_text("[]", encoding="utf-8")

def _append_feedback(entries: List[Dict[str, Any]]) -> int:
    _ensure_file()
    try:
        data = json.loads(Path(FEEDBACK_FILE).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            data = []
    except Exception:
        data = []
    data.extend(entries)
    Path(FEEDBACK_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(data)

def _train_async():
    global _is_training, _last_train_ts, _feedback_since_last
    try:
        res = run_training(FEEDBACK_FILE, POLICY_WEIGHTS, epochs=1)
        _last_train_ts = time.time()
        _feedback_since_last = 0
        print(f"[rl-train] {res}")
    finally:
        with _lock:
            _is_training = False

def _maybe_trigger_training():
    global _feedback_since_last, _is_training
    if _feedback_since_last < TRAIN_THRESHOLD:
        return
    now = time.time()
    with _lock:
        if _is_training or (now - _last_train_ts) < MIN_TRAIN_INTERVAL_SEC:
            return
        _is_training = True
        threading.Thread(target=_train_async, daemon=True).start()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "feedback_file": FEEDBACK_FILE,
        "weights": POLICY_WEIGHTS,
        "threshold": TRAIN_THRESHOLD,
        "is_training": _is_training,
        "last_train_ts": _last_train_ts,
        "pending_count": _feedback_since_last,
    }

@app.post("/feedback")
def feedback(batch: FeedbackBatch):
    entries = []
    for i, r in enumerate(batch.responses):
        reward = 1.0 if i == batch.selected_index else 0.0
        entries.append({"prompt": batch.prompt, "response": r.get("text",""), "reward": reward})
    total = _append_feedback(entries)
    # Counter erhöhen & ggf. Training triggern
    global _feedback_since_last
    _feedback_since_last += 1
    _maybe_trigger_training()
    return {"status":"ok","stored":len(entries),"total_feedback":total}

@app.post("/train")
def train_now():
    with _lock:
        global _is_training
        if _is_training:
            return {"status":"busy"}
        _is_training = True
        threading.Thread(target=_train_async, daemon=True).start()
    return {"status":"started"}
