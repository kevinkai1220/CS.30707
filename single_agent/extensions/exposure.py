"""Success-provided training control for the archived structural E1 protocol."""
from functools import lru_cache

import numpy as np
import torch

from ..env import Episode, noise, orbit_prior, replay, single, train_rules
from ..ppo import collect


def allocate(rule_ids, update_index, seed, count, totals, injections):
    totals += torch.bincount(rule_ids, minlength=len(totals))
    chosen = torch.zeros(len(rule_ids), dtype=torch.bool)
    if count == len(chosen):
        chosen[:] = True
        injections += torch.bincount(rule_ids, minlength=len(injections))
    elif count:
        ties = noise(seed, 623531+update_index, (len(rule_ids),))
        for _ in range(count):
            score = ((totals*count-injections*16)[rule_ids].float()+ties).masked_fill(chosen, -torch.inf)
            ix = int(score.argmax())
            chosen[ix] = True
            injections[rule_ids[ix]] += 1
    return chosen


def identifiable(episode, actions, *, decoy_enabled):
    def trace(e):
        return tuple(25 if hit else reward if decoy_enabled else -1
                     for _,hit,reward in replay(e,actions))
    recorded = trace(episode)
    compatible = [t for t in single(episode.start.length)
                  if any(trace(Episode(t,d))==recorded for d in range(4 if decoy_enabled else 1))]
    return compatible == [episode.start]


@lru_cache(maxsize=128)
def success_tape(episode, seed):
    rng = np.random.default_rng(seed)
    target = tuple(ord(c)-65 for c in episode.start.edges[0][0])
    for _ in range(64):
        tape = tuple(map(int,rng.integers(4,size=6-len(target))))+target
        rows = replay(episode,tape)
        if rows[-1][1] and rows[-1][0]==0 and sum(bool(r[1]) for r in rows)==1:
            if identifiable(episode,tape,decoy_enabled=True):
                return tape
    raise ValueError('No identifiable six-turn success tape')


def exposure_rollout(net, batch, draws, *, seed, index, count, totals, injections):
    rules = {r:i for i,r in enumerate(orbit_prior(train_rules('E1')))}
    ids = torch.tensor([rules[e.start] for e in batch.episodes])
    forced = allocate(ids,index,seed,count,totals,injections)
    prefix = torch.full((6,batch.size),-1,dtype=torch.long)
    for j in forced.nonzero().flatten().tolist():
        episode = batch.episodes[j]
        tape = success_tape(episode,891701+101*index+j)
        if not batch.decoy_enabled and not identifiable(episode,tape,decoy_enabled=False):
            raise ValueError('Witness does not identify the rule after decoy removal')
        prefix[:,j] = torch.tensor(tape)
    data = collect(net,batch,draws,prefix=prefix)
    mask = torch.ones_like(data['hit'])
    mask[:6] &= ~forced
    assert torch.equal((data['hit']&~mask).sum(0),forced.long())
    data['free_policy_mask'] = mask
    return data
