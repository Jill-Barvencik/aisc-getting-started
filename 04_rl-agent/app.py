from fastapi import FastAPI
from pydantic import BaseModel
from reward_model import RewardModel

app = FastAPI()
reward_model = RewardModel()

class Feedback(BaseModel):
    prompt: str
    response: str
    reward: int

@app.get("/health")
async def health():
    return {"status": "ok", "service": "rl-agent"}

# Feedback Endpoint
@app.post("/feedback")
async def receive_feedback(fb: Feedback):
    """
    Empfängt Feedback vom Backend und speichert es persistent.
    """
    entry = fb.dict()
    reward_model.add_feedback(entry)
    print(f"Received feedback: {entry}")
    return {"status": "ok"}

# Endpoint for accumulated feedback
@app.get("/policy-log")
async def get_policy_log():
    return {"feedbacks": reward_model.feedbacks}

# Endpoint for reward stats
@app.get("/reward-stats")
async def reward_stats():
    return {
        "average_reward": reward_model.average_reward(),
        "reward_per_prompt": reward_model.reward_per_prompt()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
