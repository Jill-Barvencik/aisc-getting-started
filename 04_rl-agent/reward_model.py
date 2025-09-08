import os, json
from typing import List, Dict, Any

DEFAULT_PATH = "/app/feedback.json"

class RewardModel:
    def __init__(self, path: str | None = None):
        self.path = path or os.getenv("FEEDBACK_FILE", DEFAULT_PATH)
        self.feedbacks: List[Dict[str, Any]] = self._load_data()

    def _ensure_file(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                f.write("[]")

    def _load_data(self) -> List[Dict[str, Any]]:
        self._ensure_file()
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                s = f.read().strip()
                if not s:
                    return []
                data = json.loads(s)
                return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            # Datei war leer/korrupt → zurücksetzen
            with open(self.path, "w", encoding="utf-8") as f:
                f.write("[]")
            return []

    def _save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.feedbacks, f, ensure_ascii=False, indent=2)

    def add(self, prompt: str, response: str, reward: float) -> None:
        self.feedbacks.append({"prompt": prompt, "response": response, "reward": reward})
        self._save()

    def add_batch(self, prompt: str, responses: list[dict], selected_index: int) -> int:
        # neues Frontend-Format: best=1.0, andere=0.0
        for i, r in enumerate(responses):
            rew = 1.0 if i == selected_index else 0.0
            self.feedbacks.append({"prompt": prompt, "response": r.get("text", ""), "reward": rew})
        self._save()
        return len(responses)

    def all(self) -> List[Dict[str, Any]]:
        return list(self.feedbacks)
