""" simple PPO training with approximated token-logprobs """

import json
import asyncio
import httpx
from pathlib import Path
import torch
from torch import nn
from torch.optim import Adam
import torch.nn.functional as F

""" configuration """
OLLAMA_URL = "http://ollama:11434"
MODEL_NAME = "llama3.2:1b"
FEEDBACK_FILE = Path("feedback.json")
LEARNING_RATE = 1e-5
MAX_TOKENS_CAP = 512  # max token length
DEFAULT_VOCAB_SIZE = 32000  # initiale vocab_size
HIDDEN_DIM = 128

""" load feedback """
def load_feedback(filename=FEEDBACK_FILE):
    if not Path(filename).exists():
        print(f"Feedback-Datei {filename} existiert nicht!")
        return []
    with open(filename) as f:
        feedbacks = json.load(f)
    print(f"Gefundene Feedback-Einträge: {len(feedbacks)}")
    return feedbacks

feedbacks = load_feedback()

""" policy network """
class PPOPolicy(nn.Module):
    def __init__(self, vocab_size=DEFAULT_VOCAB_SIZE, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.policy_head = nn.Linear(hidden_dim, vocab_size)  # logits per token
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # dynamic vocab size
        max_id = x.max().item()
        if max_id >= self.vocab_size:
            print(f"Aktualisiere vocab_size von {self.vocab_size} auf {max_id + 1}")
            new_emb = nn.Embedding(max_id + 1, HIDDEN_DIM)
            new_emb.weight.data[:self.vocab_size] = self.embedding.weight.data
            self.embedding = new_emb
            self.policy_head = nn.Linear(HIDDEN_DIM, max_id + 1)
            self.vocab_size = max_id + 1

        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        last_hidden = lstm_out[:, -1, :]
        logits = self.policy_head(last_hidden)
        value = self.value_head(last_hidden)
        return logits, value.squeeze(-1)

policy_net = PPOPolicy()
optimizer = Adam(policy_net.parameters(), lr=LEARNING_RATE)

async def generate_response(prompt: str):
    async with httpx.AsyncClient(timeout=60.0) as client:
        payload = {
            "model": MODEL_NAME,
            "prompt": prompt,
            "max_tokens": MAX_TOKENS_CAP,
            "stream": False
        }
        response = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
        response.raise_for_status()
        data = response.json()

        text = data.get("response", "")
        context = data.get("context", [])

        print("Response:", text)
        print("Context:", context)

        return text, context

""" ppo training loop """
async def train_loop():
    for fb in feedbacks:
        prompt = fb["prompt"]
        reward = fb["reward"]

        try:
            response_text, token_context = await generate_response(prompt)
        except Exception as e:
            print(f"Fehler bei Ollama-Anfrage für Prompt '{prompt}': {e}")
            continue

        if not token_context:
            print("Keine Token-IDs verfügbar, überspringe Eintrag.")
            print(f"Prompt: {prompt}")
            continue

        max_tokens = min(len(token_context), MAX_TOKENS_CAP)
        token_ids = torch.tensor(token_context[:max_tokens]).unsqueeze(0)  # batch=1
        logits, state_value = policy_net(token_ids)
        log_probs_pred = F.log_softmax(logits, dim=-1)
        last_token_id = token_ids[:, -1]  # shape [batch]
        selected_log_probs = log_probs_pred.gather(dim=-1, index=last_token_id.unsqueeze(-1)).squeeze(-1)

        advantage = torch.tensor([reward], dtype=torch.float) - state_value
        policy_loss = -(selected_log_probs * advantage).mean()
        value_loss = F.mse_loss(state_value, torch.tensor([reward], dtype=torch.float))
        loss = policy_loss + value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print("\n---")
        print(f"Prompt: {prompt}")
        print(f"Generated: {response_text}")
        print(f"Reward: {reward}")
        print(f"Value: {state_value.item():.3f}")
        print("---\n")

if __name__ == "__main__":
    asyncio.run(train_loop())
    print("PPO training complete!")
