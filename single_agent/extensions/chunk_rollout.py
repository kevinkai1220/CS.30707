"""On-policy collection and duration-aware PPO for action chunks."""
import torch
from torch.nn import functional as F

from ..ppo import update as primitive_update
from ..env import model_observation


def plan_tape(draws, seed):
    generator = torch.Generator().manual_seed(seed)
    extra = torch.rand(*draws.shape, 4, generator=generator)
    stops = torch.rand(draws.shape, generator=generator)
    return torch.cat((draws[..., None], extra), -1), stops


def bernoulli_entropy(logits):
    return F.softplus(logits) - logits * logits.sigmoid()


@torch.no_grad()
def collect(net, batch, draws, *, seed=711, prefix=None, offset=0,
            intervention='normal', donor=None, execution='model', random_rate=0.):
    time, width = draws.shape
    actions, spec = net.actions, net.spec
    release = len(prefix) if prefix is not None else 0
    if width != batch.size or offset < 0 or offset >= spec.execute or offset > release:
        raise ValueError('Invalid rollout width or release offset')
    if execution != 'model' and spec.interruption != 'learned':
        raise ValueError('Evaluation execution override requires the adaptive checkpoint')
    tape, stopping_tape = plan_tape(draws, seed)
    raw = torch.zeros(time, width, net.observation_width)
    cache = net.hidden_init(width, time)
    integer = torch.zeros(time, width, dtype=torch.long)
    reals = torch.zeros(time, width)
    flags = torch.zeros(time, width, dtype=torch.bool)
    data = dict(raw=raw, action=integer.clone(), reward_units=integer.clone(), state=integer.clone(),
                next_state=integer.clone(), hit=flags.clone(), value=reals.clone(),
                start=flags.clone(), boundary=integer.clone(), duration=integer.clone(),
                plans=torch.zeros(time, width, spec.plan, dtype=torch.long),
                old_logp=reals.clone(), stop_mask=flags.clone(), stop_choice=flags.clone(),
                stop_prob=reals.clone(), planned_entropy=reals.clone(),
                policy=torch.full((time, width, actions), 1. / actions),
                on_policy=(prefix is None and intervention == 'normal' and donor is None and
                           execution == 'model'))
    live = torch.zeros(width, spec.plan, dtype=torch.long)
    lp = torch.zeros(width, spec.plan)
    probabilities = torch.zeros(width, spec.plan, actions)
    slot_entropy = torch.zeros(width, spec.plan)
    elapsed = torch.zeros(width, dtype=torch.long)
    frontier = torch.zeros_like(elapsed)
    state = torch.zeros_like(elapsed)

    def read(t):
        method = intervention if intervention in ('zero', 'pins_off') and t >= release else 'normal'
        masking = None
        if intervention == 'success_memory_mask' and t >= release and release:
            masking = torch.ones(width, 1, t + 1, dtype=torch.bool)
            # Mask the provided successful transition and the mate pin at that position.
            masking[:, :, release] = False
        logits, value, meta = net.step(raw[:t], cache, method=method, mask=masking)
        h, z = meta['h'][:, 0], meta['z'][:, 0]
        if donor is not None and t >= release:
            changed = torch.cat((donor, raw[release:t]))
            lengths = torch.full((width,), len(changed))
            transferred, _ = net.read_prefix(changed, lengths, meta['q'])
            z = transferred[:, 0]
            logits = net.act(h, z)[None]
        return h, z, logits[0], value[0]

    count = min(2, spec.execute) if execution == 'fixed2' else spec.execute
    for t in range(time):
        primitive = torch.zeros(width, dtype=torch.long)
        if t >= release - offset:
            starting = torch.where(elapsed == 0)[0]
            if len(starting):
                h, z, base, value = read(t)
                sampled = net.plan_distribution(h[starting], z[starting], base[starting],
                                                tape[t, starting])
                live[starting], probabilities[starting], lp[starting], slot_entropy[starting] = sampled
                frontier[starting] = t
                data['start'][t, starting] = True
                data['plans'][t, starting] = live[starting]
                data['value'][t, starting] = value[starting]
                if spec.interruption == 'learned':
                    data['old_logp'][t, starting] = lp[starting].sum(-1)
            rows = torch.arange(width)
            primitive = live[rows, elapsed]
            data['boundary'][t] = frontier
            data['policy'][t] = probabilities[rows, elapsed]
            data['planned_entropy'][t] = slot_entropy[rows, elapsed]
            if spec.interruption != 'learned':
                data['old_logp'][frontier, rows] += lp[rows, elapsed]
            elapsed += 1
            data['duration'][frontier, rows] = elapsed
        if t < release:
            primitive = prefix[t]
        current = batch.state_at(t, state)
        state, event, reward = batch.step(t, state, primitive)
        raw[t] = model_observation(primitive, reward)
        cache = net.hidden_update(raw[t], cache)
        for key, value in (('action', primitive), ('state', current), ('next_state', state),
                           ('hit', event > 0), ('reward_units', reward)):
            data[key][t] = value
        if t < release - offset:
            continue
        ending = (elapsed == count) | (t == time - 1)
        if spec.interruption == 'event':
            # The E0/E1 success payoff is +2.5. This diagnostic observes only raw reward.
            ending |= raw[t, :, -1] >= 2.5
        if spec.interruption == 'learned' and execution in ('model', 'random'):
            eligible = torch.where(~ending & (t >= release))[0]
            if len(eligible):
                if execution == 'model':
                    h, z, _, _ = read(t + 1)
                    logit = net.stop_logit(h[eligible], z[eligible], cache.context[eligible],
                                           live[eligible], elapsed[eligible])
                    chance = logit.sigmoid()
                else:
                    chance = torch.full((len(eligible),), random_rate)
                stopped = stopping_tape[t, eligible] < chance
                data['stop_mask'][t, eligible] = True
                data['stop_choice'][t, eligible] = stopped
                data['stop_prob'][t, eligible] = chance
                if execution == 'model':
                    lp_stop = -F.binary_cross_entropy_with_logits(logit, stopped.float(), reduction='none')
                    data['old_logp'][frontier[eligible], eligible] += lp_stop
                ending[eligible] = stopped
        elapsed[ending] = 0
    data['reward'] = raw[..., -1]
    return data


def replay(net, data):
    raw = data['raw']
    time, width = raw.shape[:2]
    h, z, _, _ = net.features(raw, torch.arange(time))
    values = net.value(net.critic(net.tokens(raw))[:, :time])[..., 0].T
    t, b = torch.where(data['start'])
    states, memories = h[b, t], z[b, t]
    plans, duration = data['plans'][t, b], data['duration'][t, b]
    base = net.act(states, memories)
    adaptive = net.spec.interruption == 'learned'
    length = torch.full_like(duration, net.spec.plan) if adaptive else duration
    selected, entropy = net.likelihood(states, memories, base, plans, length)
    if adaptive:
        stop_time, stop_batch = torch.where(data['stop_mask'])
        if len(stop_time):
            begin = data['boundary'][stop_time, stop_batch]
            history = net.contextual_states(raw)[stop_batch, stop_time + 1]
            logits = net.stop_logit(h[stop_batch, stop_time + 1], z[stop_batch, stop_time + 1],
                                    history, data['plans'][begin, stop_batch], stop_time - begin + 1)
            log_stop = -F.binary_cross_entropy_with_logits(
                logits, data['stop_choice'][stop_time, stop_batch].float(), reduction='none')
            where = begin * width + stop_batch
            stop_sum = selected.new_zeros(time * width).index_add(0, where, log_stop)
            stop_ent = entropy.new_zeros(time * width).index_add(0, where, bernoulli_entropy(logits))
            selected = selected + stop_sum[t * width + b]
            entropy = entropy + stop_ent[t * width + b]
    return selected, entropy, values[t, b]


def advantages(reward, values, duration, *, gamma=.99, lam=.95):
    """Use a primitive-step lambda clock, so a K-step option propagates (gamma*lambda)^K."""
    time, width = reward.shape
    weighted = reward.clone()
    weighted[:6] *= .5
    advantage = torch.zeros_like(values)
    padded = F.pad(values, (0, 0, 0, 1))
    elapsed = torch.arange(time)
    for t in reversed(range(time)):
        rows = torch.where(duration[t] > 0)[0]
        k = duration[t, rows]
        if not len(rows):
            continue
        index = elapsed[:, None] < k
        # Every transition in the chunk is real. Terminal bootstraps are exactly zero.
        returns = (weighted[t:, rows] * index[:time-t] * gamma ** elapsed[:time-t, None]).sum(0)
        successor = t + k
        delta = returns + gamma ** k * padded[successor, rows] - values[t, rows]
        next_advantage = torch.where(successor < time, advantage[successor.clamp_max(time-1), rows], 0.)
        advantage[t, rows] = delta + (gamma * lam) ** k * next_advantage
    return advantage


def terms(data, advantage, selected, uncertainty, value):
    start = data['start']
    total = start.sum(0)
    mean = advantage.sum(0) / total
    variance = ((advantage - mean).square() * start).sum(0) / total
    normalized = ((advantage - mean) / (variance.sqrt() + 1e-8))[start]
    ratio = (selected - data['old_logp'][start]).exp()
    objective = torch.minimum(ratio * normalized, ratio.clamp(.9, 1.1) * normalized)
    target = (advantage + data['value'])[start]
    actor = -objective.mean()
    critic = .5 * (target - value).square().mean()
    per_action = (uncertainty / data['duration'][start]).mean()
    return actor, critic, per_action


def update(net, optimizer, data):
    if not data['on_policy'] or not torch.all(data['duration'].sum(0) == len(data['raw'])):
        raise ValueError('PPO expects natural trajectories with every step assigned exactly once')
    if net.spec.plan == 1:
        return primitive_update(net, optimizer, data)
    advantage = advantages(data['reward'], data['value'], data['duration'])
    logs = []
    for epoch in range(3):
        selected, uncertainty, value = replay(net, data)
        if epoch == 0:
            torch.testing.assert_close(selected, data['old_logp'][data['start']], atol=6e-5, rtol=2e-5)
            torch.testing.assert_close(value, data['value'][data['start']], atol=6e-5, rtol=2e-5)
        actor, critic, entropy = terms(data, advantage, selected, uncertainty, value)
        loss = actor + critic - .01 * entropy
        if not loss.isfinite():
            raise FloatingPointError('Non-finite Phase F PPO loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        logs.append(dict(actor_loss=float(actor.detach()), critic_loss=float(critic.detach()),
                         entropy_per_action=float(entropy.detach()),
                         joint_entropy=float(uncertainty.detach().mean()),
                         ratio_mean=float((selected.detach() - data['old_logp'][data['start']]).exp().mean())))
    return logs
