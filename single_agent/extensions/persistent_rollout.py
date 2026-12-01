"""One actual step per joint plan sample, with causal replay of the stored suffix."""
import torch

from ..ppo import gae
from ..env import model_observation
from .chunking import entropy
from .chunk_rollout import plan_tape

from .persistent import CONTROL, H, N, observed_suffix, sample_plan, sequence_index


@torch.no_grad()
def collect(net,batch,draws,*,seed=711,prefix=None,plan_hook=None,memory='normal'):
    time,width = draws.shape
    release = 0 if prefix is None else len(prefix)
    tape,_ = plan_tape(draws,seed)
    raw = torch.zeros(time,width,net.observation_width)
    cache = net.hidden_init(width,time)
    state = torch.zeros(width,dtype=torch.long)
    incoming = torch.full((width,H-1),-1,dtype=torch.long)
    records = []
    for t in range(time):
        current = batch.state_at(t,state)
        sent = torch.full((width,H),-1,dtype=torch.long)
        effective = incoming
        policy = torch.full((width,N),1./N)
        lp = torch.zeros(width)
        value = torch.zeros(width)
        if t < release:
            move = prefix[t]
        else:
            if net.plan_kind == CONTROL:
                effective = observed_suffix(raw,t,width)
            if plan_hook is not None:
                effective = plan_hook(t,effective,current)
            logits,values,features = net.step(raw[:t],cache,method=memory)
            h,z = features['h'][:,0],features['z'][:,0]
            full = net.full_logp(h,z,logits[0],effective)
            sent = sample_plan(full,tape[t])
            policy = net.marginal(full,N,1).exp()
            lp = full.gather(1,sequence_index(sent)[:,None])[:,0]
            value = net.incoming_value(h,values[0],effective)
            move = sent[:,0]
        state,event,reward = batch.step(t,state,move)
        raw[t] = model_observation(move,reward)
        cache = net.hidden_update(raw[t],cache)
        records.append((move,current,state,event>0,reward,policy,lp,value,effective,sent))
        if t >= release:
            incoming = sent[:,1:]
    keys = ('action','state','next_state','hit','reward_units','policy','old_logp','value','incoming','plans')
    data = dict(zip(keys,map(torch.stack,zip(*records))))
    data.update(raw=raw,reward=raw[..., -1],
                on_policy=prefix is None and plan_hook is None and memory == 'normal')
    return data


def replay(net,data):
    raw = data['raw']
    time,width = raw.shape[:2]
    h,z,_,_ = net.features(raw,torch.arange(time))
    base_value = net.value(net.critic(net.tokens(raw))[:,:time])[...,0].T
    h,z = [x.transpose(0,1).reshape(time*width,N,-1) for x in (h,z)]
    incoming = data['incoming'].flatten(0,1)
    code = sequence_index(data['plans']).flatten()
    parts = []
    for idx in torch.arange(time*width).split(64):
        full = net.full_logp(h[idx],z[idx],net.act(h[idx],z[idx]),incoming[idx])
        parts.append((full.gather(1,code[idx,None])[:,0],entropy(full),
                      entropy(net.marginal(full,N,1))))
    selected,joint,primitive = [torch.cat(x).reshape(time,width) for x in zip(*parts)]
    values = net.incoming_value(h,base_value.flatten(),incoming).reshape(time,width)
    return selected,joint,primitive,values


def update(net,opt,data):
    if not data['on_policy']:
        raise ValueError('PPO requires observed natural rollouts with no interventions')
    weighted = data['reward'].clone()
    weighted[:6] *= .5
    advantage = gae(weighted,data['value'],.95)
    target = advantage+data['value']
    normalized = (advantage-advantage.mean(0))/(advantage.std(0,unbiased=False)+1e-8)
    logs = []
    for epoch in range(3):
        lp,joint,primitive,value = replay(net,data)
        if not epoch:
            torch.testing.assert_close(lp,data['old_logp'],atol=6e-5,rtol=2e-5)
            torch.testing.assert_close(value,data['value'],atol=6e-5,rtol=2e-5)
        change = lp-data['old_logp']
        ratio = change.exp()
        actor = -torch.minimum(ratio*normalized,ratio.clamp(.9,1.1)*normalized).mean()
        critic = .5*(target-value).square().mean()
        loss = actor+critic-.01*joint.mean()/H
        if not loss.isfinite():
            raise FloatingPointError('Non-finite Phase G PPO loss')
        opt.zero_grad()
        loss.backward()
        grad = torch.stack([p.grad.detach().norm().square() for p in net.parameters() if p.grad is not None])
        opt.step()
        logs.append(dict(actor_loss=float(actor.detach()),critic_loss=float(critic.detach()),
                         joint_entropy=float(joint.detach().mean()),primitive_entropy=float(primitive.detach().mean()),
                         clip_fraction=float(((ratio-1).abs()>.1000001).float().mean()),
                         approximate_kl=float((ratio-1-change).detach().mean()),
                         log_ratio_variance=float(change.detach().var(unbiased=False)),
                         gradient_norm=float(grad.sum().sqrt())))
    return logs
