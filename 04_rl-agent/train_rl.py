import os, time, random
import threading
import numpy as np
from typing import List, Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI, Request, BackgroundTasks

from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    AutoModelForSequenceClassification
)
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

app = FastAPI()

HF_MODEL_ID            = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
HF_HOME                = os.getenv("HF_HOME", "/root/.cache/huggingface")

POLICY_DIR             = os.getenv("POLICY_DIR", "/shared/policy")
REWARD_DIR             = os.getenv("REWARD_DIR", "/shared/reward")

TRAIN_THRESHOLD        = int(os.getenv("TRAIN_THRESHOLD", "10"))
MIN_TRAIN_INTERVAL_SEC = int(os.getenv("MIN_TRAIN_INTERVAL_SEC", "60"))
PPO_BATCH_SIZE         = int(os.getenv("PPO_BATCH_SIZE", "4"))   
GEN_MAX_NEW_TOKENS     = int(os.getenv("GEN_MAX_NEW_TOKENS", "64"))
RM_MAX_LEN             = int(os.getenv("RM_MAX_LEN", "512"))

os.environ.setdefault("HF_HOME", HF_HOME)
_DEVICE = torch.device("cpu")

feedback_bundle_buffer: List[Dict[str, Any]] = []
last_train_time = 0.0
_train_lock = threading.Lock()
_is_training = False

def _load_or_init_rm():
    if os.path.isdir(REWARD_DIR) and os.path.exists(os.path.join(REWARD_DIR, "config.json")):
        rm_tok = AutoTokenizer.from_pretrained(REWARD_DIR, use_fast=True)
        rm = AutoModelForSequenceClassification.from_pretrained(REWARD_DIR, num_labels=1)
    else:
        base_id = os.getenv("RM_BASE", "distilbert-base-uncased")
        rm_tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
        rm = AutoModelForSequenceClassification.from_pretrained(base_id, num_labels=1)
    rm.to(_DEVICE).train()
    return rm_tok, rm

def _rm_pointwise_train(rm_tok, rm, items, steps=80, lr=2e-5, pos_weight=None):
    if not items:
        return
    opt = optim.AdamW(rm.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if pos_weight is not None else nn.BCEWithLogitsLoss()
    rm.train()
    for _ in range(steps):
        batch = random.sample(items, min(8, len(items)))
        texts = [f"[PROMPT]\n{p}\n[RESPONSE]\n{a}" for (p,a,y) in batch]
        ys = torch.tensor([y for (_,_,y) in batch], dtype=torch.float32, device=_DEVICE)
        t = rm_tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=RM_MAX_LEN).to(_DEVICE)
        opt.zero_grad()
        logits = rm(**t).logits.squeeze(-1)
        loss = loss_fn(logits, ys)
        loss.backward()
        opt.step()
    rm.eval()

def _rm_pairwise_train(rm_tok, rm, pairs: List[Tuple[str,str,str]], steps:int=100, lr:float=2e-5):
    """
    Pairwise Bradley-Terry: max log σ( r(pos) - r(neg) )
    pairs: (prompt, pos_text, neg_text)
    """
    opt = optim.AdamW(rm.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    rm.train()
    for _ in range(steps):
        if not pairs: break
        batch = random.sample(pairs, min(4, len(pairs)))
        pos_ins = [f"[PROMPT]\n{p}\n[RESPONSE]\n{pos}" for (p,pos,neg) in batch]
        neg_ins = [f"[PROMPT]\n{p}\n[RESPONSE]\n{neg}" for (p,pos,neg) in batch]
        pos_t = rm_tok(pos_ins, return_tensors="pt", truncation=True, max_length=RM_MAX_LEN, padding=True).to(_DEVICE)
        neg_t = rm_tok(neg_ins, return_tensors="pt", truncation=True, max_length=RM_MAX_LEN, padding=True).to(_DEVICE)

        opt.zero_grad()
        r_pos = rm(**pos_t).logits.squeeze(-1)  # (B,)
        r_neg = rm(**neg_t).logits.squeeze(-1)  # (B,)
        logits = r_pos - r_neg
        targets = torch.ones_like(logits)
        loss = loss_fn(logits, targets)
        loss.backward()
        opt.step()
    rm.eval()

def _save_rm(rm_tok, rm):
    os.makedirs(REWARD_DIR, exist_ok=True)
    rm_tok.save_pretrained(REWARD_DIR)
    rm.save_pretrained(REWARD_DIR)
    print(f"[rm] saved to {REWARD_DIR}")

def _load_or_init_policy_with_value_head():
    if os.path.isdir(POLICY_DIR) and os.path.exists(os.path.join(POLICY_DIR, "config.json")):
        tok = AutoTokenizer.from_pretrained(POLICY_DIR, use_fast=True)
        policy = AutoModelForCausalLMWithValueHead.from_pretrained(POLICY_DIR)
    else:
        tok = AutoTokenizer.from_pretrained(HF_MODEL_ID, use_fast=True)
        base = AutoModelForCausalLM.from_pretrained(HF_MODEL_ID)
        policy = AutoModelForCausalLMWithValueHead.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    policy.to(_DEVICE).train()
    return tok, policy

def _policy_generate(tok, policy, prompts: List[str],
                     max_new_tokens: int = GEN_MAX_NEW_TOKENS,
                     temperature: float = 0.7):
    sys_inst = "Antworte sehr kurz und präzise."
    chats = [
        f"<|im_start|>system\n{sys_inst}<|im_end|>\n"
        f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
        for p in prompts
    ]
    inputs = tok(chats, return_tensors="pt", padding=True).to(_DEVICE)
    with torch.no_grad():
        out = policy.pretrained_model.generate(
            **inputs, do_sample=True, top_p=0.9, temperature=temperature,
            max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id
        )
    decoded = tok.batch_decode(out, skip_special_tokens=False)

    texts = []
    for t in decoded:
        if "<|im_start|>assistant" in t:
            t = t.split("<|im_start|>assistant", 1)[-1]
        if "<|im_end|>" in t:
            t = t.split("<|im_end|>", 1)[0]
        t = t.strip()
        if not t:
            t = tok.decode(out[0], skip_special_tokens=True).strip()
        texts.append(t)
    return texts

def _rm_score_batch(rm_tok, rm, prompts: List[str], responses: List[str]) -> List[float]:
    rm.eval()
    pairs = [f"[PROMPT]\n{p}\n[RESPONSE]\n{r}" for p, r in zip(prompts, responses)]
    t = rm_tok(pairs, return_tensors="pt", truncation=True, max_length=RM_MAX_LEN, padding=True).to(_DEVICE)
    with torch.no_grad():
        logits = rm(**t).logits.squeeze(-1)
        scores = torch.sigmoid(logits).tolist()
    return [float(max(0.0, min(1.0, s))) for s in scores]


def _ppo_update(rm_tok, rm, prompts_pool: List[str]):
    tok, policy = _load_or_init_policy_with_value_head()

    cfg = PPOConfig(
        batch_size=min(PPO_BATCH_SIZE, len(prompts_pool)),
        mini_batch_size=2,
        optimize_cuda_cache=False,
        ppo_epochs=1, 
        learning_rate=1e-5,
        adap_kl_ctrl=True,
        target_kl=0.1
    )
    trainer = PPOTrainer(
        config=cfg,
        model=policy,
        tokenizer=tok
    )

    batch_prompts = random.sample(prompts_pool, min(cfg.batch_size, len(prompts_pool)))
    responses = _policy_generate(tok, policy, batch_prompts, max_new_tokens=GEN_MAX_NEW_TOKENS)
    rewards = _rm_score_batch(rm_tok, rm, batch_prompts, responses)

    r = np.asarray(rewards, dtype=np.float32)
    r = (r - r.mean()) / (r.std() + 1e-8)
    reward_tensors = [torch.tensor(x, dtype=torch.float32) for x in r.tolist()]
    trainer.step(batch_prompts, responses, reward_tensors)

    os.makedirs(POLICY_DIR, exist_ok=True)
    policy.save_pretrained(POLICY_DIR)
    tok.save_pretrained(POLICY_DIR)
    print(f"[ppo] policy saved to {POLICY_DIR}")

def _build_pointwise_from_feedback(bundles):
    items = []  # (prompt, text, y)
    for b in bundles:
        p = b.get("prompt", "")
        res = b.get("responses", [])
        sel = b.get("selected_index", None)
        if not p or not isinstance(res, list):
            continue
        if sel == -1:
            # none-good: alle negativ
            for r in res:
                txt = r.get("text", "")
                if txt:
                    items.append((p, txt, 0.0))
        elif isinstance(sel, int) and 0 <= sel < len(res):
            for i, r in enumerate(res):
                txt = r.get("text", "")
                if not txt:
                    continue
                y = 1.0 if i == sel else 0.0
                items.append((p, txt, y))
    return items

def _build_pairwise_from_feedback(bundles: List[Dict[str,Any]]) -> List[Tuple[str,str,str]]:
    pairs: List[Tuple[str,str,str]] = []
    for b in bundles:
        p = b.get("prompt","")
        res = b.get("responses",[])
        sel = b.get("selected_index", None)
        if not p or not isinstance(res, list) or sel is None: continue
        if not (0 <= int(sel) < len(res)): continue
        pos = res[int(sel)].get("text","")
        for i, r in enumerate(res):
            if i == int(sel): continue
            neg = r.get("text","")
            if pos and neg:
                pairs.append((p, pos, neg))
    return pairs

def _train_all():
    global feedback_bundle_buffer, last_train_time
    if not feedback_bundle_buffer: return

    rm_tok, rm = _load_or_init_rm()

    pairs = _build_pairwise_from_feedback(feedback_bundle_buffer)
    if pairs:
        _rm_pairwise_train(rm_tok, rm, pairs, steps=80, lr=2e-5)
    else:
        print("[rm] keine Paare vorhanden – überspringe RM-Training")

    items = _build_pointwise_from_feedback(feedback_bundle_buffer)
    if items:
        pos_cnt = sum(1 for (_,_,y) in items if y >= 0.5)
        neg_cnt = len(items) - pos_cnt
        pos_weight = None
        if pos_cnt > 0 and neg_cnt > 0:
            pos_weight = torch.tensor(neg_cnt/pos_cnt, dtype=torch.float32, device=_DEVICE)
        _rm_pointwise_train(rm_tok, rm, items, steps=80, lr=2e-5, pos_weight=pos_weight)
    else:
        print("[rm] keine punktweise Antwort vorhanden – überspringe RM-Training")
    
    _save_rm(rm_tok, rm)
    
    prompts_pool = list({b.get("prompt","") for b in feedback_bundle_buffer if b.get("prompt")})
    if prompts_pool:
        _ppo_update(rm_tok, rm, prompts_pool)
    else:
        print("[ppo] keine Prompts vorhanden – überspringe PPO")

    feedback_bundle_buffer = []
    last_train_time = time.time()

def _maybe_train_async():
    global _is_training
    if _is_training:
        return
    with _train_lock:
        if _is_training:
            return
        _is_training = True
        try:
            _train_all()
        finally:
            _is_training = False

@app.post("/feedback")
async def receive_feedback(req: Request, background_tasks: BackgroundTasks):
    global feedback_bundle_buffer, last_train_time
    bundle = await req.json()
    if not isinstance(bundle, dict):
        print("[feedback] invalid bundle"); return {"status":"ignored"}
    feedback_bundle_buffer.append(bundle)
    n = len(feedback_bundle_buffer)
    print(f"[feedback] bundle received ({n}/{TRAIN_THRESHOLD})")

    if n >= TRAIN_THRESHOLD and (time.time() - last_train_time) >= MIN_TRAIN_INTERVAL_SEC:
        print("[train] auto trigger (background) …")
        background_tasks.add_task(_maybe_train_async)
    return {"status":"ok", "buffer_size": n}

@app.post("/train")
async def trigger_train():
    print("[train] manual trigger (background) …")
    _maybe_train_async()
    return {"status":"trained"}
