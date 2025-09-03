import json
import os
from collections import defaultdict

DATA_FILE = "feedback.json"

class RewardModel:
    def __init__(self, data_file=DATA_FILE):
        self.data_file = data_file
        self.feedbacks = self._load_data()

    def _load_data(self):
        if os.path.exists(self.data_file):
            with open(self.data_file, "r") as f:
                return json.load(f)
        return []

    def add_feedback(self, entry):
        self.feedbacks.append(entry)
        with open(self.data_file, "w") as f:
            json.dump(self.feedbacks, f, indent=2)

    def average_reward(self):
        """ average reward over all feedbacks"""
        if not self.feedbacks:
            return 0.0
        total = sum(f["reward"] for f in self.feedbacks)
        return total / len(self.feedbacks)

    def reward_per_prompt(self):
        """ average reward per prompt """
        stats = defaultdict(list)
        for f in self.feedbacks:
            stats[f["prompt"]].append(f["reward"])
        return {k: sum(v) / len(v) for k, v in stats.items()}
