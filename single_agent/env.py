from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product

import numpy as np
import torch
from torch.nn.functional import one_hot

HORIZON, OBS_WIDTH = 60, 11
RULES = tuple(''.join(p) for p in permutations('ABCD', 2))


def e0_observation(action, reward, bit, valid):
    return torch.cat((one_hot(action, 8).float(), bit[..., None].float(),
                      valid[..., None].float(), reward[..., None]), -1)


def signature(seq):
    labels={}
    return ''.join(chr(65+labels.setdefault(a,len(labels))) for a in seq)


@dataclass(frozen=True,order=True)
class Task:
    edges: tuple[tuple[str,int],...]

    def __post_init__(self):
        seqs=[s for s,_ in self.edges]
        if tuple(sorted(self.edges))!=self.edges or len(set(seqs))!=len(seqs):
            raise ValueError('Use unique, sorted targets')
        if any(not s or r<=3 for s,r in self.edges) or len({len(s) for s in seqs})>1:
            raise ValueError('Targets must be nonempty, equally long, with success reward above decoy')

    @property
    def name(self):
        return '+'.join(f'{s}:{r}' for s,r in self.edges) or 'absent'

    @property
    def length(self):
        return len(self.edges[0][0]) if self.edges else 0

    @property
    def orbit(self):
        return signature(self.edges[0][0]) if len(self.edges)==1 else self.topology

    @property
    def topology(self):
        if len(self.edges)<2:
            return 'single' if self.edges else 'absent'
        a,b=(s for s,_ in self.edges)
        if a[0]==b[0]:
            return 'shared_starter'
        if a[-1]==b[-1]:
            return 'shared_completion'
        if len(set(a+b))==4:
            return 'disjoint'
        return 'other'


def task(*targets):
    return Task(tuple(sorted((x,25) if isinstance(x,str) else x for x in targets)))


@lru_cache(maxsize=None)
def single(length,n=4):
    alphabet='ABCDEFGH'[:n]
    # The length-two bridge uses precisely the distinct targets of E0.
    rules=permutations(alphabet,2) if length==2 else product(alphabet,repeat=length)
    return tuple(task(''.join(s)) for s in rules)


@dataclass(frozen=True)
class Episode:
    start: Task
    decoy: int
    changes: tuple[tuple[int,Task],...]=()

    @property
    def name(self):
        return self.start.name+''.join(f'@{turn}>{target.name}' for turn,target in self.changes)


@dataclass(frozen=True)
class Compiled:
    prefixes: tuple[str,...]
    advance: tuple[tuple[int,...],...]
    event: tuple[tuple[int,...],...]


@lru_cache(maxsize=None)
def compile_task(spec,n=4,safe=False):
    targets={s:i+1 for i,(s,_) in enumerate(spec.edges)}
    prefixes=('',*sorted({s[:i] for s in targets for i in range(1,len(s))},key=lambda x:(len(x),x)))
    index={prefix:i for i,prefix in enumerate(prefixes)}
    letters='ABCDEFGH'[:n]
    if any(set(s)-set(letters) for s in targets):
        raise ValueError('Target contains an unavailable primitive')
    moves=tuple(tuple(index.get(p+a,0) for a in letters)+((0,) if safe else ()) for p in prefixes)
    hits=tuple(tuple(targets.get(p+a,0) for a in letters)+((0,) if safe else ()) for p in prefixes)
    return Compiled(prefixes,moves,hits)


@lru_cache(maxsize=4096)
def tables(spec,n=4,safe=False):
    compiled=compile_task(spec,n,safe)
    nxt=np.array(compiled.advance,dtype=np.int64)
    hit=np.array(compiled.event,dtype=np.int64)
    payoff=np.array([0,*[r for _,r in spec.edges]],dtype=np.int64)[hit]
    return nxt,hit,payoff


class Batch:
    def __init__(self,episodes,horizon=HORIZON,n=4,safe=False,decoy_enabled=True):
        self.decoy_enabled=decoy_enabled
        self.episodes=tuple(episodes)
        self.size=len(self.episodes)
        self.horizon=horizon
        self.actions=n+int(safe)
        self.decoy=torch.tensor([e.decoy for e in self.episodes])
        specs=sorted({t for e in self.episodes for t in (e.start,*(s for _,s in e.changes))})
        indices={t:i for i,t in enumerate(specs)}
        arrays=[tables(t,n,safe) for t in specs]
        states=max(len(x[0]) for x in arrays)
        pad=lambda a: np.pad(a,((0,states-len(a)),(0,0)))
        self.next,self.hit,self.pay=(torch.tensor(np.stack([pad(a[i]) for a in arrays])) for i in range(3))
        self.table=torch.tensor([indices[e.start] for e in self.episodes]).repeat(horizon,1)
        self.reset=torch.zeros(horizon,self.size,dtype=torch.bool)
        self.regime=torch.zeros_like(self.table)
        for i,e in enumerate(self.episodes):
            for j,(turn,target) in enumerate(e.changes,1):
                self.table[turn-1:,i]=indices[target]
                self.reset[turn-1,i]=True
                self.regime[turn-1:,i]=j
        self.safe_index=n if safe else None

    def state_at(self,turn,state):
        return torch.where(self.reset[turn],0,state)

    def step(self,turn,state,action):
        state=self.state_at(turn,state)
        ix=self.table[turn],state,action
        target=self.hit[ix]
        reward=torch.where((action==self.decoy) & self.decoy_enabled,3,-1)
        if self.safe_index is not None:
            reward=torch.where(action==self.safe_index,4,reward)
        reward=torch.where(target>0,self.pay[ix],reward)
        return self.next[ix],target,reward


def model_observation(action,reward):
    absent=torch.zeros_like(action,dtype=torch.bool)
    return e0_observation(action,reward.float()/10,absent,absent)


def replay(episode,actions):
    """Scalar evaluator replay, with decisions in integer reward units."""
    state=0
    current=episode.start
    switches=dict(episode.changes)
    output=[]
    for turn,a in enumerate(actions,1):
        if turn in switches:
            current=switches[turn]
            state=0
        nxt,event,pay=tables(current)
        e=int(event[state,a])
        r=int(pay[state,a]) if e else 3 if a==episode.decoy else -1
        state=int(nxt[state,a])
        output.append((state,e,r))
    return output


def by_orbit(cases):
    return {name:tuple(t for t in cases if t.orbit==name) for name in sorted({t.orbit for t in cases})}


def add_groups(groups):
    """Equal mass per group, where inner values are explicit conditional priors."""
    out={}
    for group in groups:
        if isinstance(group,dict):
            prior=group
        else:
            prior={t:1/len(group) for t in group}
        for t,p in prior.items():
            out[t]=out.get(t,0)+p/len(groups)
    return out


def orbit_prior(cases):
    return add_groups(list(by_orbit(cases).values()))


def train_rules(env):
    return tuple(t for t in single(2 if env == 'E0' else 3)
                 if (t.edges[0][0] != 'AB' if env == 'E0' else t.orbit != 'ABA'))


def noise(seed, stream, shape, upper=None):
    rng = torch.Generator().manual_seed(seed * 1000003 + stream)
    return torch.rand(shape, generator=rng) if upper is None else torch.randint(upper, shape, generator=rng)


def training_batch(env, seed, index):
    tasks = train_rules(env)
    stream = 4 * index
    if env == 'E0':
        select = noise(seed, stream, (16,), len(tasks)).tolist()
        decoys = noise(seed, stream + 2, (16,), 4).tolist()
        draws = noise(seed, stream + 3, (HORIZON, 16))
    else:
        prior = orbit_prior(tasks)
        tasks = list(prior)
        rng = np.random.default_rng(np.random.SeedSequence([57413, seed, index]))
        select = rng.choice(len(tasks), 16, p=list(prior.values()))
        decoys = noise(seed, stream + 1, (16,), 4).tolist()
        draws = noise(seed, stream + 2, (HORIZON, 16))
    return [Episode(tasks[i], d) for i, d in zip(select, decoys)], draws
