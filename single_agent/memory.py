from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TriggerConfig:
    prior_count: int = 4
    prior_mean: float = 0.0
    prior_std: float = 0.1
    std_floor: float = 0.05
    multiplier: float = 2.0


class RewardSurprise:
    def __init__(self, batch, config):
        self.config = config
        self.mean = torch.full((batch,), config.prior_mean)
        self.count = config.prior_count
        self.m2 = torch.full((batch,), config.prior_count * config.prior_std**2)
        self.active = torch.zeros(batch, dtype=torch.bool)

    def observe(self, reward):
        threshold = self.multiplier_threshold()
        surprise = reward - self.mean
        event = surprise > threshold
        self.active = self.active | event
        self.count += 1
        self.mean = self.mean + surprise / self.count
        self.m2 = self.m2 + surprise * (reward - self.mean)
        return event, surprise, threshold

    def multiplier_threshold(self):
        return self.config.multiplier * (self.m2 / self.count).clamp_min(self.config.std_floor**2).sqrt()
