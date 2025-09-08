import os
import json
import math
import httpx
import torch
import torch.nn as nn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from collections import OrderedDict
from typing import Dict, Any, List, Optional, Union

FEEDBACK_COUNT = 0
app = FastAPI()

# CORS for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL      = os.getenv("OLLAMA_URL", "http://ollama:11434")
DEFAULT_MODEL   = os.getenv("DEFAULT_MODEL", "llama3.2:1b")
RL_AGENT_URL    = os.getenv("RL_AGENT_URL", "http://rl-agent:8001")
POLICY_WEIGHTS  = os.getenv("POLICY_WEIGHTS", "/shared/policy_value.pt")
VOCAB_PATH      = os.getenv("VOCAB_PATH", "/shared/vocab.json")

NUM_PREDICT     = int(os.getenv("NUM_PREDICT", "112"))
NUM_CANDIDATES  = int(os.getenv("NUM_CANDIDATES", "3"))

class PolicyNetLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

class PolicyNetLSTM(nn.Module):
    def __init__(self, sd: Dict[str, torch.Tensor]):
        super().__init__()
        emb_w = sd["embedding.weight"]
        num_embeddings, emb_dim = emb_w.shape
        w_ih = sd["lstm.weight_ih_l0"]
        hidden = w_ih.shape[0] // 4
        self.embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=emb_dim)
        self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=hidden, batch_first=True)
        pol_w = sd["policy_head.weight"]
        out_dim = pol_w.shape[0]
        self.policy_head = nn.Linear(hidden, out_dim)
        if "value_head.weight" in sd and "value_head.bias" in sd:
            self.value_head = nn.Linear(hidden, sd["value_head.weight"].shape[0])
        else:
            self.value_head = None
        self.load_state_dict(sd, strict=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids)
        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]
        logits = self.policy_head(h_last)
        return logits

policy_model: Optional[nn.Module] = None
_policy_mtime: float = 0.0
_vocab: Optional[Dict[str, int]] = None
_vocab_tried_once: bool = False

def _is_lstm_state_dict(obj: Any) -> bool:
    if not isinstance(obj, (dict, OrderedDict)):
        return False
    keys = set(obj.keys())
    expect = {"embedding.weight", "lstm.weight_ih_l0", "lstm.weight_hh_l0", "policy_head.weight"}
    return expect.issubset(keys)

def _as_model(obj: Any) -> nn.Module:
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, (dict, OrderedDict)):
        if _is_lstm_state_dict(obj):
            return PolicyNetLSTM(obj)
        if set(obj.keys()) == {"fc.weight", "fc.bias"} or all(k.startswith("fc.") for k in obj.keys()):
            m = PolicyNetLinear()
            m.load_state_dict(obj, strict=True)
            return m
        raise ValueError(f"Unknown state_dict format (keys sample: {list(obj.keys())[:5]} ...)")
    raise TypeError(f"Unexpected weights type: {type(obj)}")

def _try_load_policy():
    global policy_model, _policy_mtime
    if not os.path.exists(POLICY_WEIGHTS):
        return
    try:
        mtime = os.path.getmtime(POLICY_WEIGHTS)
    except OSError:
        return
    if mtime <= _policy_mtime:
        return
    try:
        raw = torch.load(POLICY_WEIGHTS, map_location="cpu", weights_only=True)
        model = _as_model(raw)
        model.eval()
        with torch.no_grad():
            _ = model(torch.tensor([[1.0]], dtype=torch.float32))
        policy_model = model
        _policy_mtime = mtime
        print(f"[policy] Weights (re)geladen: {POLICY_WEIGHTS} (mtime={mtime})")
    except Exception as e:
        print(f"[policy] Fehler beim Laden: {e}")

def _load_vocab() -> Optional[Dict[str, int]]:
    global _vocab, _vocab_tried_once
    if _vocab is not None:
        return _vocab
    if _vocab_tried_once:
        return None
    _vocab_tried_once = True
    if not os.path.exists(VOCAB_PATH):
        print(f"[vocab] not found at {VOCAB_PATH} – using heuristic fallback for LSTM.")
        return None
    try:
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("vocab.json is not a mapping")
        _vocab = {str(k): int(v) for k, v in data.items()}
        print(f"[vocab] loaded: {len(_vocab)} entries")
        return _vocab
    except Exception as e:
        print(f"[vocab] load error: {e} – using heuristic fallback.")
        return None

def _encode_with_vocab(text: str, vocab: Dict[str, int], unk_token: str = "<UNK>", max_len: int = 256) -> List[int]:
    unk_id = vocab.get(unk_token, None)
    ids: List[int] = []
    for ch in text:
        if ch in vocab:
            ids.append(vocab[ch])
        elif unk_id is not None:
            ids.append(unk_id)
        if len(ids) >= max_len:
            break
    if not ids and unk_id is not None:
        ids = [unk_id]
    return ids

def _sigmoid(x: float) -> float:
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def _heuristic_score(text: str, prompt: str) -> float:
    t = (text or "").strip()
    p = (prompt or "").strip()
    L = len(t)
    len_feat = math.log(1 + L) / 6.0
    uniq = len(set(t)) if t else 0
    div_feat = (uniq / max(1.0, L))
    def words(s: str) -> set:
        return set(w.lower() for w in s.split())
    ws_t, ws_p = words(t), words(p)
    inter = len(ws_t & ws_p)
    union = len(ws_t | ws_p) or 1
    jacc = inter / union
    end_bonus = 0.1 if (len(t) > 0 and t[-1] in ".!?") else 0.0
    z = 1.2 * len_feat + 0.8 * div_feat + 0.6 * jacc + end_bonus - 0.8
    return float(_sigmoid(z))

def _score_text_with_policy(text: str, prompt: str) -> float:
    if policy_model is None:
        return _heuristic_score(text, prompt)
    try:
        policy_model.eval()
        with torch.no_grad():
            if isinstance(policy_model, PolicyNetLinear):
                # --- Änderung: Feature = nur Antwortlänge ---
                x = torch.tensor([[float(len(text))]], dtype=torch.float32)
                logits = policy_model(x)
                return float(torch.sigmoid(logits).item())
            else:
                vocab = _load_vocab()
                if vocab is None:
                    return _heuristic_score(text, prompt)
                ids = _encode_with_vocab(prompt + "\n" + text, vocab)
                token_tensor = torch.tensor([ids], dtype=torch.long)
                logits = policy_model(token_tensor)
                return float(torch.sigmoid(logits).item())
    except Exception as e:
        print(f"[score] error: {e}")
        return _heuristic_score(text, prompt)

# Try to load on startup
_try_load_policy()

async def _ollama_generate(prompt: str, seed: int | None = None) -> str:
    payload: Dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "prompt": f"Antworte sehr kurz und präzise:\n{prompt}",
        "num_predict": NUM_PREDICT,
        "stream": False,
        "options": {"temperature": 0.7, "top_p": 0.9, "seed": seed or 0, "num_ctx": 256, "max_tokens": 64}
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
        r.raise_for_status()
        data = r.json()
        return (data.get("response") or "").strip()

@app.get("/health")
async def health():
    return {"status": "healthy", "ok": True, "service": "backend"}

@app.post("/generate")
async def generate(request: Request):
    body = await request.json()
    prompt: str = body.get("prompt", "")
    _try_load_policy()

    seeds: List[int] = [11, 22, 33][:NUM_CANDIDATES]
    responses: List[Dict[str, Union[str, float, int]]] = []

    for s in seeds:
        try:
            text = await _ollama_generate(prompt, seed=s)
        except Exception as e:
            text = f"(Generation error: {e})"
        score = _score_text_with_policy(text, prompt)
        responses.append({"text": text, "score": score, "seed": s})

    selected_index = max(range(len(responses)), key=lambda i: float(responses[i].get("score") or 0.0)) if responses else 0

    return {"prompt": prompt, "responses": responses, "selected_index": selected_index}

@app.post("/feedback")
async def feedback(request: Request):
    global FEEDBACK_COUNT
    payload = await request.json()

    prompt = payload.get("prompt", "")
    responses = payload.get("responses", [])
    sel = payload.get("selected_index", None)

    if not prompt or not isinstance(responses, list) or sel is None:
        print("[feedback] invalid input ->", payload)
        return {"status": "ignored"}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            for i, resp in enumerate(responses):
                reward = 1 if i == int(sel) else 0
                fb = {"prompt": prompt, "response": resp.get("text", ""), "reward": reward}
                await client.post(f"{RL_AGENT_URL}/feedback", json=fb)
    except Exception as e:
        print(f"[feedback] forward failed: {e}")
        return {"status": "forward_error"}

    FEEDBACK_COUNT += 1
    if FEEDBACK_COUNT % 10 == 0:
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                await client.post(f"{RL_AGENT_URL}/train", json={"reason": "auto-10"})
            print("[feedback] auto-train triggered")
        except Exception as e:
            print(f"[feedback] train trigger failed: {e}")

    return {"status": "ok"}
