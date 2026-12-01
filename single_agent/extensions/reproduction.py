"""Sequential probability of teacher actions with stochastic suffix carry."""
import torch

from ..ppo import sample_action
from ..env import model_observation
from .chunking import sequences

from .persistent import H, N


def exact(score,target,initial,suffixes,actions=N):
    """Sum unnormalized mass over all incoming suffixes after each teacher action."""
    state = initial[None]
    log_weight = torch.zeros(1,dtype=torch.float64)
    for t,action in enumerate(target):
        compatible = [x.reshape(len(x),actions,-1)[:,action].double()
                      for x in (score(t,part) for part in state.split(64))]
        next_mass = torch.cat(compatible)+log_weight[:,None]
        log_weight = next_mass.logsumexp(0)
        state = suffixes
    return log_weight.logsumexp(0).exp().item()


def conditioned_mc(score,target,initial,suffixes,draws,actions=N):
    """Conditional suffix sampling, weighted by each realized action marginal."""
    state = initial.expand(len(draws),-1)
    weight = torch.ones(len(draws),dtype=torch.float64)
    continuation = []
    for t,action in enumerate(target):
        block = torch.cat([score(t,part).reshape(len(part),actions,-1)[:,action]
                           for part in state.split(64)])
        marginal = block.logsumexp(-1).double().exp()
        continuation.append(float((weight*marginal).sum()/weight.sum().clamp_min(1e-300)))
        weight *= marginal
        state = suffixes[sample_action(block.softmax(-1),draws[:,t])]
    se = float(weight.std(unbiased=True)/len(draws)**.5) if len(draws)>1 else None
    return float(weight.mean()), se, continuation


@torch.no_grad()
def teacher_context(net,batch,prefix,continuation):
    actions = torch.cat((prefix,continuation))
    state = torch.zeros(batch.size,dtype=torch.long)
    raw = []
    for t,a in enumerate(actions):
        state,_,pay = batch.step(t,state,a)
        raw.append(model_observation(a,pay))
    raw = torch.stack(raw)
    steps = torch.arange(len(prefix),len(actions))
    h,z,_,_ = net.features(raw,steps)
    return h,z,net.act(h,z)


def lookup(net,h,z,base):
    def score(t,prior):
        count = len(prior)
        return net.full_logp(h[t].expand(count,-1,-1), z[t].expand(count,-1,-1),
                             base[t].expand(count,-1),prior)
    return score


def suffix_table():
    return sequences(N,H-1)
