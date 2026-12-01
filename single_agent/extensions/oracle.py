"""Diagnostic-only incoming plans generated from evaluator-visible simulator state."""
from functools import lru_cache
from itertools import permutations

import torch

from ..env import replay, tables
from .chunking import sequences

from .persistent import H, N


@lru_cache(maxsize=None)
def outcome_plans(episode,state):
    """Enumerate alternative valid-width plans and the earliest tick of any true success."""
    transition,hit,_ = (torch.as_tensor(x) for x in tables(episode.start))
    plans = sequences(N,H-1)
    progress = torch.full((len(plans),),state)
    first = torch.full_like(progress,H)
    for t,action in enumerate(plans.T):
        done = hit[progress,action]>0
        first = torch.where(done & (first==H),t+1,first)
        progress = transition[progress,action]
    return plans,first


def oracle_pair(episode,state):
    """Prefer a no-hit foil using precisely the same action multiset."""
    plans,timing = outcome_plans(episode,state)
    target = [ord(a)-65 for a in episode.start.edges[0][0]]
    preferred = torch.tensor((target*H)[state:state+H-1])
    correct = preferred if torch.any((plans==preferred).all(1)&(timing==timing.min())) else plans[timing.argmin()]
    invalid = plans[timing==H]
    if len(invalid)==0:
        raise ValueError('No unsuccessful incoming plan exists')
    equal = (invalid.sort(-1).values==correct.sort().values).all(-1)
    options = invalid[equal] if equal.any() else invalid
    # Match counts when possible, then select a different first action when feasible.
    mismatching = options[:,0]!=correct[0]
    if mismatching.any():
        options = options[mismatching]
    close = (options != correct).sum(dim=-1)
    return correct,options[close.argmin()],bool(equal.any())


def witness_state(episode,prefix):
    rows = replay(episode,prefix)
    return rows[-1][0] if rows else 0


def no_success_prefix(episode,success):
    """Same release turn, simulator progress and final primitive action when feasible."""
    # The success reward itself is intentionally absent; search observable tapes only for evaluation.
    target_state = witness_state(episode,success)
    generator = torch.Generator().manual_seed(48051+sum((i+1)*a for i,a in enumerate(success)))
    candidates = torch.randint(N,(3072,len(success)),generator=generator)
    candidates[:2048,-1] = success[-1]
    transition,hit,_ = (torch.as_tensor(x) for x in tables(episode.start))
    state = torch.zeros(len(candidates),dtype=torch.long)
    found = torch.zeros_like(state,dtype=torch.bool)
    for action in candidates.T:
        found |= hit[state,action]>0
        state = transition[state,action]
    eligible = (~found)&(state==target_state)
    if not eligible.any():
        raise ValueError('Could not prepare a no-success witness with matching progress')
    return candidates[eligible][0]


def transformed(incoming,kind,turn):
    """Length- and action-multiset-matched interventions on valid slots."""
    if kind=='removed':
        return torch.full_like(incoming,-1)
    result = incoming.clone()
    for i,row in enumerate(incoming):
        slots = row>=0
        actual = row[slots].tolist()
        options = sorted(set(permutations(actual))-{tuple(actual)})
        if not options:
            continue
        if kind=='shuffle':
            proposal = tuple(reversed(actual))
            chosen = proposal if proposal!=tuple(actual) else options[0]
        else:
            generator = torch.Generator().manual_seed(71399+131*turn+i)
            chosen = options[int(torch.randint(len(options),(1,),generator=generator))]
        result[i,slots] = torch.tensor(chosen)
    return result
