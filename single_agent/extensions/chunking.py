"""Equivariant sequence policies over the existing Phase E EQ backbone."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from ..models import EquivariantPolicy
from ..ppo import sample_action


@dataclass(frozen=True)
class Spec:
    plan: int
    execute: int
    decoder: str = 'ar'
    interruption: str = 'none'


SPECS = {
    'EQ': Spec(1, 1),
    'EQ-AR2': Spec(2, 2),
    'EQ-AR3': Spec(3, 3),
    'EQ-AR5': Spec(5, 5),
    'EQ-AR5-P2': Spec(5, 2),
    'EQ-IND5': Spec(5, 5, 'independent'),
    'EQ-Joint3': Spec(3, 3, 'joint'),
    'EQ-Joint5': Spec(5, 5, 'joint'),
    'EQ-Joint5-P2': Spec(5, 2, 'joint'),
    'EQ-Joint5-P1': Spec(5, 1, 'joint'),
    'EQ-AR5-Event': Spec(5, 5, interruption='event'),
    'EQ-AR5-Adaptive': Spec(5, 5, interruption='learned'),
}
PRIMARY = ('EQ-AR2', 'EQ-AR3', 'EQ-AR5')
SECONDARY = ('EQ-Joint5', 'EQ-Joint5-P2', 'EQ-AR5-Event', 'EQ-AR5-Adaptive',
             'EQ-Joint5-P1', 'EQ-Joint3', 'EQ-IND5')
PAIRS = tuple(combinations(range(5), 2))


@lru_cache(maxsize=None)
def sequences(actions, length):
    return torch.cartesian_prod(*[torch.arange(actions)] * length)


def entropy(logp):
    return -(logp.exp() * logp).sum(-1)


class ChunkEQ(EquivariantPolicy):
    def __init__(self, variant):
        super().__init__()
        self.spec = SPECS[variant]
        if self.spec.plan == 1:
            return
        if self.spec.decoder == 'joint':
            self.joint_encode = nn.Linear(64, 8)
            self.joint_slots = nn.ModuleList(nn.Linear(8, 16) for _ in range(self.spec.plan))
            self.joint_relations = nn.Linear(len(PAIRS), 16, bias=False)
            self.joint_score = nn.Linear(16, 1)
        else:
            self.decode = nn.Sequential(nn.Linear(64 + 4 + 4 + len(PAIRS) + 5, 32),
                                        nn.Tanh(), nn.Linear(32, 1))
        if self.spec.interruption == 'learned':
            self.stop = nn.Sequential(nn.Linear(96 + 5 + 5 + len(PAIRS), 32),
                                      nn.Tanh(), nn.Linear(32, 1))

    def ar_logits(self, h, z, base, prefix, position):
        if position == 0:
            return base
        batch, actions = base.shape
        visible = prefix[:, :position] if self.spec.decoder == 'ar' else prefix[:, :0]
        own = (visible[:, None] == torch.arange(actions, device=base.device)[None, :, None])
        own = F.pad(own, (0, 4 - visible.shape[1])).to(base.dtype)
        valid = (torch.arange(4, device=base.device) < visible.shape[1]).to(base.dtype)
        pair = base.new_zeros(batch, len(PAIRS))
        for i, (left, right) in enumerate(PAIRS):
            if right < visible.shape[1]:
                pair[:, i] = visible[:, left] == visible[:, right]
        pos = F.one_hot(torch.tensor(position, device=base.device), 5).to(base.dtype)
        context = torch.cat((h, z, own, valid.expand(batch, actions, -1),
                             pair[:, None].expand(-1, actions, -1),
                             pos.expand(batch, actions, -1)), dim=-1)
        return base + self.decode(context).squeeze(-1)

    def joint_logp(self, h, z, base, *, score_depth=None):
        depth = self.spec.plan if score_depth is None else score_depth
        if not 1 <= depth <= self.spec.plan:
            raise ValueError('Joint scorer depth must be within the plan')
        actions = base.shape[-1]
        table = sequences(actions, self.spec.plan).to(base.device)
        relation = base.new_zeros(len(table), len(PAIRS))
        for i, (left, right) in enumerate(PAIRS):
            if right < depth:
                relation[:, i] = table[:, left] == table[:, right]
        scored = self.joint_relations(relation)[None]
        features = self.joint_encode(torch.cat((h, z), -1))
        primitive = base.new_zeros(len(base), len(table))
        for i, linear in enumerate(self.joint_slots[:depth]):
            indices = table[:, i]
            scored = scored + linear(features)[:, indices]
            primitive = primitive + base[:, indices]
        logits = primitive + self.joint_score(scored.tanh()).squeeze(-1)
        return logits.log_softmax(-1)

    @staticmethod
    def marginal(full, actions, depth):
        return full.reshape(len(full), actions**depth, -1).logsumexp(-1)

    def store_context(self, hidden, encoded, valid):
        if self.spec.interruption == 'learned':
            previous = hidden.context if hidden.context is not None else torch.zeros_like(encoded)
            hidden.context = torch.where(valid[:, None, None], encoded, previous)

    def contextual_states(self, raw):
        relative, ids = self.relative_tokens(raw)
        return self.actor(relative, ids).transpose(1, 2)

    def stop_logit(self, h, z, recent, plan, executed):
        batch, actions, _ = h.shape
        own = plan[:, None] == torch.arange(actions, device=h.device)[None, :, None]
        pair = torch.stack([plan[:, i] == plan[:, j] for i, j in PAIRS], -1)
        pos = F.one_hot(executed - 1, 5)
        structure = torch.cat((pair, pos), -1).to(h.dtype)
        context = torch.cat((h, z, recent, own.to(h.dtype),
                             structure[:, None].expand(batch, actions, -1)), -1)
        return self.stop(context).mean(1).squeeze(-1)

    def plan_distribution(self, h, z, base, draws):
        """Sample complete plans, returning primitive conditional probabilities."""
        batch, actions = base.shape
        choices = torch.empty((batch, 0), dtype=torch.long, device=base.device)
        probabilities, logparts, entropies = [], [], []
        if self.spec.decoder == 'joint':
            full = self.joint_logp(h, z, base)
            code = choices.new_zeros(batch)
        rows = torch.arange(batch, device=base.device)
        for i in range(self.spec.plan):
            if self.spec.decoder == 'joint':
                prefix_mass = self.marginal(full, actions, i + 1).reshape(batch, -1, actions)
                logits = prefix_mass[rows, code]
            else:
                logits = self.ar_logits(h, z, base, choices, i)
            lp = logits.log_softmax(-1)
            action = sample_action(lp.exp(), draws[:, i])
            choices = torch.cat((choices, action[:, None]), -1)
            probabilities.append(lp.exp())
            logparts.append(lp[rows, action])
            entropies.append(entropy(lp))
            if self.spec.decoder == 'joint':
                code = code * actions + action
        return choices, torch.stack(probabilities, 1), torch.stack(logparts, 1), torch.stack(entropies, 1)

    def likelihood(self, h, z, base, plan, length):
        """Replay the full sampled plan or its executed marginal, chosen by caller."""
        actions = base.shape[-1]
        if self.spec.decoder == 'joint':
            logp = base.new_zeros(len(base))
            uncertainty = logp.clone()
            # Blocks bound intermediate sequence activations during the PPO replay.
            for depth in range(1, self.spec.plan + 1):
                selected = (length == depth).nonzero(as_tuple=True)[0]
                for indices in selected.split(64):
                    if not len(indices):
                        continue
                    lp = self.marginal(self.joint_logp(h[indices], z[indices], base[indices]),
                                       actions, depth)
                    code = plan.new_zeros(len(indices))
                    for step in range(depth):
                        code = code * actions + plan[indices, step]
                    logp = logp.index_copy(0, indices, lp.gather(1, code[:, None])[:, 0])
                    uncertainty = uncertainty.index_copy(0, indices, entropy(lp))
            return logp, uncertainty

        logp, uncertainty = base.new_zeros(len(base)), base.new_zeros(len(base))
        for i in range(int(length.max())):
            lp = self.ar_logits(h, z, base, plan, i).log_softmax(-1)
            active = length > i
            logp = logp + active * lp.gather(1, plan[:, i, None])[:, 0]
            uncertainty = uncertainty + active * entropy(lp)
        return logp, uncertainty


def build(variant, seed=11):
    torch.manual_seed(seed)
    return ChunkEQ(variant)
