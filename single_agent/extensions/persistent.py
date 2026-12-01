"""Joint policy with a separately stored incoming plan."""
from itertools import combinations

import torch
from torch import nn

from ..ppo import sample_action
from .chunking import ChunkEQ, sequences

PERSISTENT = 'EQ-Joint5-P1-Persistent'
REFINE = 'EQ-Joint5-P1-Refine'
CONTROL = 'EQ-Joint5-P1-StatelessFullJoint'
PRIMARY = (PERSISTENT, REFINE)
H = 5
N = 4
PAIRS = tuple(combinations(range(H-1), 2))
PLAN_WIDTH = 2*(H-1) + len(PAIRS)


def plan_features(incoming, dtype):
    """Candidate-relative features. -1 is an invalid slot, irrespective of its position."""
    valid = incoming >= 0
    own = incoming[:, None] == torch.arange(N, device=incoming.device)[None, :, None]
    pairs = torch.stack([valid[:, i] & valid[:, j] & (incoming[:, i] == incoming[:, j])
                         for i, j in PAIRS], -1)
    return torch.cat((own, valid[:, None].expand(-1,N,-1),
                      pairs[:, None].expand(-1,N,-1)), -1).to(dtype)


def observed_suffix(raw, time, width):
    """Stateless control receives only the four most recent realized observations."""
    begin = max(0, time-H+1)
    prior = raw[begin:time, :, :N].transpose(0,1)
    rendered = torch.full((width,H-1),-1,dtype=torch.long,device=raw.device)
    if time > begin:
        rendered[:,begin-time:] = prior.argmax(-1).masked_fill(~prior.bool().any(-1),-1)
    return rendered


def sequence_index(plan):
    radix = N**torch.arange(plan.shape[-1]-1,-1,-1,device=plan.device)
    return (plan*radix).sum(dim=-1)


class PlanEQ(ChunkEQ):
    def __init__(self, kind):
        super().__init__('EQ-Joint5-P1')
        self.plan_kind = kind
        if kind != REFINE:
            self.plan_actor = nn.Sequential(nn.Linear(PLAN_WIDTH,16),nn.Tanh(),nn.Linear(16,32))
        else:
            self.plan_actor = nn.Sequential(nn.Linear(64+PLAN_WIDTH+H+1,16),nn.Tanh(),nn.Linear(16,1))
        self.plan_value = nn.Sequential(nn.Linear(32+PLAN_WIDTH,16),nn.Tanh(),nn.Linear(16,1))
        with torch.no_grad():
            self.plan_actor[-1].weight.mul_(.10)
            self.plan_value[-1].weight.mul_(.10)

    def full_logp(self, h, z, base, incoming, *, enabled=True):
        if not enabled:
            return self.joint_logp(h,z,base)
        features = plan_features(incoming,h.dtype)
        valid = (incoming>=0).any(-1).to(h.dtype)
        if self.plan_kind != REFINE:
            residual = self.plan_actor(features)*valid[:,None,None]
            return self.joint_logp(h+residual,z,base)
        positions = torch.eye(H,device=h.device,dtype=h.dtype)
        aligned = torch.cat((features[...,:H-1],torch.zeros_like(features[...,:1])),dim=-1)
        shape = (len(h),N,H)
        repeated = torch.cat((h,z,features),-1)[:,:,None].expand(*shape,-1)
        per_slot = torch.cat((repeated,positions.expand(*shape,-1),aligned[...,None]),dim=-1)
        edits = self.plan_actor(per_slot)[...,0]
        ids = sequences(N,H).to(h.device)
        residual = edits[:,ids,torch.arange(H,device=h.device)].sum(-1)*valid[:,None]
        return (self.joint_logp(h,z,base)+residual).log_softmax(-1)

    def incoming_value(self, h, value, incoming, *, enabled=True):
        if not enabled:
            return value
        x = torch.cat((h.detach(),plan_features(incoming,h.dtype)),-1)
        residual = self.plan_value(x)[...,0].mean(1)
        return value+residual*(incoming>=0).any(-1)

    def optimize(self):
        optimizer = super().optimize()
        added = {id(p) for p in self.plan_value.parameters()}
        optimizer.param_groups[0]['params'] = [p for p in optimizer.param_groups[0]['params'] if id(p) not in added]
        optimizer.param_groups[1]['params'].extend(self.plan_value.parameters())
        return optimizer


def sample_plan(full, draws):
    """The same ordered primitive conditionals and draw slots as Phase F."""
    count = len(full)
    rows = torch.arange(count,device=full.device)
    code = torch.zeros(count,dtype=torch.long,device=full.device)
    choices = []
    # A balanced logsumexp tree covers each suffix once.
    marginal = [full]
    for depth in range(H-1,0,-1):
        marginal.append(marginal[-1].reshape(count,N**depth,N).logsumexp(-1))
    for step, mass in enumerate(reversed(marginal)):
        condition = mass.reshape(count,-1,N)[rows,code].softmax(-1)
        choice = sample_action(condition,draws[:,step])
        choices.append(choice)
        code = N*code+choice
    return torch.stack(choices,-1)


def build(kind, seed=11):
    if kind not in (*PRIMARY,CONTROL):
        raise ValueError(f'Unknown Phase G family {kind}')
    torch.manual_seed(seed)
    return PlanEQ(kind)
