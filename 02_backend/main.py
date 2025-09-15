import os, math
from typing import Dict, Any, List, Optional, Union

import torch
import threading, time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from fastapi import BackgroundTasks

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

HF_MODEL_ID      = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
HF_HOME          = os.getenv("HF_HOME", "/root/.cache/huggingface")
NUM_PREDICT      = int(os.getenv("NUM_PREDICT", "64"))
NUM_CANDIDATES   = int(os.getenv("NUM_CANDIDATES", "3"))

POLICY_DIR       = os.getenv("POLICY_DIR", "/shared/policy")
REWARD_DIR       = os.getenv("REWARD_DIR", "/shared/reward")
RL_AGENT_URL     = os.getenv("RL_AGENT_URL", "http://rl-agent:8001")

_READY = False
_READY_DETAIL = "booting"
_READY_TS = 0.0

os.environ.setdefault("HF_HOME", HF_HOME)
_DEVICE = torch.device("cpu")

def _load_policy_model_and_tokenizer():
    policy_path = POLICY_DIR if (os.path.isdir(POLICY_DIR) and os.path.exists(os.path.join(POLICY_DIR, "config.json"))) else HF_MODEL_ID
    tok = AutoTokenizer.from_pretrained(policy_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        policy_path,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(_DEVICE)
    model.eval()
    return tok, model

_TOKENIZER, _POLICY = _load_policy_model_and_tokenizer()

def _load_reward_model():
    if os.path.isdir(REWARD_DIR) and os.path.exists(os.path.join(REWARD_DIR, "config.json")):
        try:
            rm_tok = AutoTokenizer.from_pretrained(REWARD_DIR, use_fast=True)
            rm = AutoModelForSequenceClassification.from_pretrained(REWARD_DIR, num_labels=1).to(_DEVICE)
            rm.eval()
            return rm_tok, rm
        except Exception as e:
            print(f"[reward] load error: {e}")
    return None, None

_RM_TOKENIZER, _RM = _load_reward_model()

def _sigmoid(x: float) -> float:
    try: return 1 / (1 + math.exp(-x))
    except OverflowError: return 0.0 if x < 0 else 1.0

def _heuristic_score(text: str, prompt: str) -> float:
    t=(text or "").strip(); p=(prompt or "").strip()
    L=len(t); len_feat=math.log(1+L)/6.0
    uniq=len(set(t)) if t else 0; div_feat=(uniq/max(1.0,L))
    ws_t=set(w.lower() for w in t.split()); ws_p=set(w.lower() for w in p.split())
    jacc=(len(ws_t & ws_p)/ (len(ws_t|ws_p) or 1))
    end_bonus=0.1 if (len(t)>0 and t[-1] in ".!?") else 0.0
    z=1.2*len_feat+0.8*div_feat+0.6*jacc+end_bonus-0.8
    return float(_sigmoid(z))

def _score_with_rm(prompt: str, text: str) -> float:
    if _RM is None or _RM_TOKENIZER is None:
        return _heuristic_score(text, prompt)
    try:
        pair = f"[PROMPT]\n{prompt}\n[RESPONSE]\n{text}"
        inputs = _RM_TOKENIZER(pair, return_tensors="pt", truncation=True, max_length=512).to(_DEVICE)
        with torch.no_grad():
            out = _RM(**inputs)
            val = float(torch.sigmoid(out.logits).item())
            return max(0.0, min(1.0, val))
    except Exception as e:
        print(f"[score] rm error: {e}")
        return _heuristic_score(text, prompt)

def _build_chat_text(prompt: str) -> str:
    sys_inst = "Antworte sehr kurz und präzise."
    return f"<|im_start|>system\n{sys_inst}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

def _qwen_generate(prompt: str, seed: Optional[int] = None) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    text = _build_chat_text(prompt)
    inputs = _TOKENIZER(text, return_tensors="pt").to(_DEVICE)

    with torch.no_grad():
        out_ids = _POLICY.generate(
            **inputs,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            max_new_tokens=NUM_PREDICT,
            pad_token_id=_TOKENIZER.eos_token_id
        )

    out_text = _TOKENIZER.decode(out_ids[0], skip_special_tokens=False)

    if "<|im_start|>assistant" in out_text:
        out_text = out_text.split("<|im_start|>assistant", 1)[-1]
    if "<|im_end|>" in out_text:
        out_text = out_text.split("<|im_end|>", 1)[0]

    out_text = out_text.strip()

    if not out_text:
        out_text = _TOKENIZER.decode(out_ids[0], skip_special_tokens=True).strip()

    return out_text

def _maybe_reload_policy_and_rm():
    global _TOKENIZER, _POLICY, _RM_TOKENIZER, _RM
    if os.path.isdir(POLICY_DIR) and os.path.exists(os.path.join(POLICY_DIR, "config.json")):
        try:
            _TOKENIZER, _POLICY = _load_policy_model_and_tokenizer()
            print("[policy] reloaded from /shared")
        except Exception as e:
            print(f"[policy] reload failed: {e}")
    if os.path.isdir(REWARD_DIR) and os.path.exists(os.path.join(REWARD_DIR, "config.json")):
        try:
            _RM_TOKENIZER, _RM = _load_reward_model()
            print("[reward] reloaded from /shared")
        except Exception as e:
            print(f"[reward] reload failed: {e}")

def _warmup_once():
    global _READY, _READY_DETAIL, _READY_TS
    try:
        _READY = False
        _READY_DETAIL = "loading models"
        _maybe_reload_policy_and_rm()

        try:
            _ = _qwen_generate("Warmup", seed=42)
        except Exception as e:
            print(f"[warmup] generate error (ignored): {e}")

        _READY = True
        _READY_DETAIL = "ready"
        _READY_TS = time.time()
        print("[warmup] backend ready")
    except Exception as e:
        _READY = False
        _READY_DETAIL = f"warmup_failed: {e}"
        print(f"[warmup] failed: {e}")


@app.get("/")
async def root():
    return "ok"

@app.get("/health")
async def health():
    return {"status": "healthy", "ok": True, "service": "backend", "model": HF_MODEL_ID}

@app.get("/ready")
async def ready():
    return {
        "ready": bool(_READY),
        "detail": _READY_DETAIL,
        "ts": _READY_TS
    }

@app.post("/generate")
async def generate(req: Request):
    body = await req.json()
    prompt: str = body.get("prompt","")
    _maybe_reload_policy_and_rm()

    seeds = [11,22,33][:NUM_CANDIDATES]
    responses: List[Dict[str, Union[str,float,int]]] = []
    for s in seeds:
        try:
            text = _qwen_generate(prompt, seed=s)
        except Exception as e:
            text = f"(Generation error: {e})"
        score = _score_with_rm(prompt, text)
        responses.append({"text":text, "score":score, "seed":s})

    selected = max(range(len(responses)), key=lambda i: float(responses[i]["score"])) if responses else 0
    return {"prompt":prompt, "responses":responses, "selected_index":selected}

@app.post("/feedback")
async def feedback(req: Request, background_tasks: BackgroundTasks): 
    payload = await req.json()
    try:
        sel = payload.get("selected_index", None)

        if sel == -1:
            for r in payload.get("responses", []):
                r["score"] = 0.0

        async def _forward(p):
            import httpx, asyncio
            # robuster: längere Timeouts + Retries mit kleinem Backoff
            timeout = httpx.Timeout(read=15.0, write=15.0, connect=5.0, pool=None)
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        resp = await client.post(f"{RL_AGENT_URL}/feedback", json=p)
                        if resp.status_code < 400:
                            return
                        raise RuntimeError(f"bad status {resp.status_code}: {resp.text[:200]}")
                except Exception as e:
                    print(f"[feedback] forward failed (try {attempt+1}/3): {repr(e)}")
                    await asyncio.sleep(0.8 * (attempt + 1))

        background_tasks.add_task(_forward, payload)

        background_tasks.add_task(_forward, payload)

        return {"status": "queued"}
    except Exception as e:
        print(f"[feedback] error: {e}")
        return {"status": "error", "error": str(e)}

@app.on_event("startup")
async def on_startup():
    threading.Thread(target=_warmup_once, daemon=True).start()