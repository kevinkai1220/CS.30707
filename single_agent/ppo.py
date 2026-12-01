import math

import torch

from .env import model_observation


def sample_action(probabilities, draws):
    cdf = probabilities.cumsum(-1)
    return (draws[:, None] >= cdf / cdf[:, -1:]).sum(-1).clamp_max(probabilities.shape[-1] - 1)


@torch.no_grad()
def collect(net, batch, draws, *, prefix=None, intervention='real', donor=None, native=False,
            intervention_start=None):
    time, width = draws.shape
    release = 0 if prefix is None else len(prefix)
    intervention_start = release if intervention_start is None else intervention_start
    progress = torch.zeros(width, dtype=torch.long)
    raw = torch.zeros(time, width, 11)
    cache = net.hidden_init(width, time) if net is not None else None
    first = torch.zeros(width, dtype=torch.long)
    if intervention == 'success_mask':
        lengths = torch.tensor([episode.start.length for episode in batch.episodes])[:, None]
    records = []
    for t, draw in enumerate(draws):
        if net is None:
            probability = torch.full((width, 4), .25)
            logp, value = probability.log(), torch.zeros(width)
        else:
            arm = intervention if t >= intervention_start else 'real'
            mask, changed = None, None
            if arm == 'success_mask':
                positions = torch.arange(t+1)[None]
                relevant = (positions <= first[:, None]) & (positions > first[:, None]-lengths)
                mask = (~(relevant & (first > 0)[:, None]))[:, None]
            method = {'zero': 'zero', 'pins_off': 'pins_off'}.get(arm, 'normal')
            logits, values, meta = net.step(raw[:t], cache, method=method, mask=mask)
            if t and arm == 'reverse_order':
                changed = raw[:t].flip(0)
            elif t and arm == 'reverse_rewards':
                changed = raw[:t].clone()
                changed[:-1, :, -1] = changed[:-1, :, -1].flip(0)
            elif arm == 'donor':
                changed = torch.cat((donor, raw[intervention_start:t]))
            if changed is not None:
                z, _ = net.read_prefix(changed, torch.full((width,), t), meta['q'])
                logits = net.act(meta['h'], z).transpose(0, 1)
            logits, value = logits[0], values[0]
            if native:
                probability = logits.softmax(-1)
                logp = probability.log()
            else:
                logp = logits.log_softmax(-1)
                probability = logp.exp()
        action = sample_action(probability, draw)
        if t < release:
            action = torch.where(prefix[t] >= 0, prefix[t], action)
        state = batch.state_at(t, progress)
        progress, event, reward_units = batch.step(t, progress, action)
        hit = event > 0
        first = torch.where((first == 0) & hit, t+1, first)
        raw[t] = model_observation(action, reward_units)
        records.append((action, hit, state, progress, value, logp.gather(1, action[:, None])[:, 0], probability))
        if net is not None:
            cache = net.hidden_update(raw[t], cache)
    labels = ('action', 'hit', 'state', 'next_state', 'value', 'old_logp', 'policy')
    return dict(zip(labels, map(torch.stack, zip(*records)))) | dict(raw=raw, reward=raw[..., -1])


def gae(reward, value, lam=.95):
    advantage = torch.empty_like(value)
    carry = following = 0.
    for t in reversed(range(len(value))):
        carry = reward[t] + .99 * following - value[t] + .99 * lam * carry
        advantage[t], following = carry, value[t]
    return advantage


def targets(data):
    reward = data['reward'].clone()
    reward[:6] *= .5
    adv = gae(reward, data['value'])
    free = data.get('free_policy_mask')
    if free is None:
        normalized = (adv - adv.mean(0)) / (adv.std(0, unbiased=False) + 1e-8)
    else:
        count = free.sum(0)
        if free.dtype != torch.bool or free.shape != adv.shape or (count == 0).any():
            raise ValueError('Every episode must have at least one free action')
        mean = (adv * free).sum(0) / count
        std = (((adv - mean).square() * free).sum(0) / count).sqrt()
        normalized = (adv - mean) / (std + 1e-8)
    return normalized, adv + data['value']


def loss(net, data, adv, target, *, verify=False):
    logits, value, _ = net(data['raw'], torch.arange(len(data['raw'])), chosen=data['action'])
    lp = logits.log_softmax(-1)
    selected = lp.gather(-1, data['action'][..., None])[..., 0]
    if verify:
        torch.testing.assert_close(selected, data['old_logp'], atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(value, data['value'], atol=3e-5, rtol=1e-5)
    ratio = (selected - data['old_logp']).exp()
    surrogate = torch.minimum(ratio*adv, ratio.clamp(.9,1.1)*adv)
    confidence = (lp.exp()*lp).sum(-1)
    critic_error = (value-target).square()
    free = data.get('free_policy_mask')
    if free is not None:
        surrogate, confidence, critic_error = surrogate[free], confidence[free], critic_error[free]
    return -surrogate.mean() + .01*confidence.mean() + .5*critic_error.mean()


def update(net, optimizer, data):
    adv, target = targets(data)
    losses = []
    for epoch in range(3):
        total = loss(net, data, adv, target, verify=epoch == 0)
        if not math.isfinite(total.item()):
            raise FloatingPointError('Non-finite PPO loss')
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(total.item())
    return losses
