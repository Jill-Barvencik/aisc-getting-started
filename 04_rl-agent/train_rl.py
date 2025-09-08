import os, time
import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI, Request

app = FastAPI()

FEEDBACK_FILE = os.getenv("FEEDBACK_FILE", "/shared/feedback.json")
POLICY_WEIGHTS = os.getenv("POLICY_WEIGHTS", "/shared/policy_value.pt")
TRAIN_THRESHOLD = int(os.getenv("TRAIN_THRESHOLD", "10"))
MIN_TRAIN_INTERVAL_SEC = int(os.getenv("MIN_TRAIN_INTERVAL_SEC", "60"))

feedback_buffer = []
last_train_time = 0.0

class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)
    def forward(self, x):
        return self.fc(x)

policy_net = PolicyNet()

def save_model():
    torch.save(policy_net.state_dict(), POLICY_WEIGHTS)
    print(f"[train] Weights gespeichert → {POLICY_WEIGHTS}")

def train_model():
    global feedback_buffer, last_train_time
    if not feedback_buffer:
        return

    xs = torch.tensor([[float(sample["x"])] for sample in feedback_buffer], dtype=torch.float32)
    ys = torch.tensor([[float(sample["y"])] for sample in feedback_buffer], dtype=torch.float32)

    opt = optim.Adam(policy_net.parameters(), lr=0.003, weight_decay=1e-4)  # sanfter
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(80):  # etwas länger, aber kleine Schritte
        opt.zero_grad()
        loss = loss_fn(policy_net(xs), ys)
        loss.backward()
        opt.step()

    save_model()
    feedback_buffer = []
    last_train_time = time.time()

@app.post("/feedback")
async def receive_feedback(request: Request):
    global feedback_buffer, last_train_time
    fb = await request.json()

    # bevorzugt Antwortlänge (falls mitgesendet), sonst Promptlänge
    if "reward" in fb and ("response" in fb or "prompt" in fb):
        resp_text = fb.get("response", "")
        x = float(len(resp_text)) if resp_text else float(len(fb.get("prompt", "")))
        y = float(fb.get("reward", 0))
        feedback_buffer.append({"x": x, "y": y})
        print(f"[feedback] x={x:.0f}, y={y}  ({len(feedback_buffer)}/{TRAIN_THRESHOLD})")
    else:
        print("[feedback] Warnung: Ungültiges Feedback-Format")

    if len(feedback_buffer) >= TRAIN_THRESHOLD and (time.time() - last_train_time) >= MIN_TRAIN_INTERVAL_SEC:
        print("[train] Starte Training …")
        train_model()

    return {"status": "ok"}

@app.post("/train")
async def trigger_train():
    print("[train] Manuell getriggert …")
    train_model()
    return {"status": "trained"}
