"""Reuse the full causal actor sequence as candidate-specific current state."""
import torch
from torch import nn

from ..models import (
    EquivariantPolicy, RelativeBlock, RelativeEncoder,
)
from ..models import HEADS, LAYERS, WIDTH

VARIANTS=('EQ-CQ','EQ-CS','EQ-R','EQ-CS-R')
BUCKET_EDGES=(0,1,2,3,4,8,16)


class LagBlock(RelativeBlock):
    def __init__(self):
        super().__init__()
        self.lag=nn.Parameter(torch.zeros(HEADS,len(BUCKET_EDGES)+1))
        self.register_buffer('edges',torch.tensor(BUCKET_EDGES),persistent=False)

    def attention_bias(self,relations,t):
        bias=super().attention_bias(relations,t)
        _,rows,cols=relations.shape
        query=torch.arange(t,t+rows,device=relations.device)
        key=torch.arange(cols,device=relations.device)
        bucket=torch.bucketize((query[:,None]-key[None,:]).clamp_min(0),self.edges)
        lag=self.lag[:,bucket]
        # The BOS token keeps its special equality bias and has no coordinate origin.
        return bias+lag.masked_fill((query[:,None]==0)|(key[None,:]==0),0.)


class LagEncoder(RelativeEncoder):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList(LagBlock() for _ in range(LAYERS))

    def position_signal(self,t,length):
        return 0.


class ContextualEQ(EquivariantPolicy):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        if variant in ('EQ-R','EQ-CS-R'):
            old=self.actor
            self.actor=LagEncoder()
            rest=self.actor.load_state_dict(old.state_dict(),strict=False)
            if set(rest.missing_keys)!={f'blocks.{i}.lag' for i in range(LAYERS)} or rest.unexpected_keys:
                raise RuntimeError('Relative encoder must reuse all original parameters')
        # Use an independent initialization stream so shared CQ/CS/CS-R branches match.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99173+torch.initial_seed())
            self.state_query=self.projection() if variant!='EQ-R' else None
            self.state_scorer=self.projection() if variant in ('EQ-CS','EQ-CS-R') else None

    @staticmethod
    def projection():
        layer=nn.Linear(WIDTH,WIDTH,bias=False)
        with torch.no_grad():
            layer.weight.mul_(.01)
        return layer

    def condition(self,h,state,*,query_context=True,score_context=True):
        q=self.query(h)
        if state is not None:
            if self.state_query is not None and query_context:
                q=q+self.state_query(state)
            if self.state_scorer is not None and score_context:
                h=h+self.state_scorer(state)
        return h,q

    @staticmethod
    def last_valid_context(encoded,ids,steps):
        positions=torch.arange(ids.shape[1],device=ids.device)
        last=(positions*(ids>=0)).cummax(-1).values[:,steps]
        selection=last[:,None,:,None].expand(-1,encoded.shape[1],-1,encoded.shape[-1])
        return (encoded.gather(2,selection)*(last[:,None,:,None]>0)).transpose(1,2)

    def actor_inputs(self,raw,steps,suppress=False):
        relative,ids=self.relative_tokens(raw)
        encoded=self.actor(relative,ids)
        state=self.last_valid_context(encoded,ids,steps) if self.state_query is not None else None
        h,q=self.condition(self.local(relative[:,:,steps]).transpose(1,2),state)
        return h,q,torch.zeros(h.shape[:2],dtype=torch.long),self.tokens(raw),encoded

    def store_context(self,hidden,encoded,valid):
        if self.state_query is None:
            return
        previous=hidden.context if hidden.context is not None else torch.zeros_like(encoded)
        hidden.context=torch.where(valid[:,None,None],encoded,previous)

    def stream_read_inputs(self,hidden,query_context=True,score_context=True,context_override=None):
        context=hidden.context[:,None] if hidden.context is not None else None
        if context_override is not None:
            context=context_override
        h=self.local(hidden.relative.transpose(1,2))
        return self.condition(h,context,query_context=query_context,score_context=score_context)


def build(variant,seed=11,n=4):
    torch.manual_seed(seed)
    if variant not in (*VARIANTS,'EQ'):
        raise ValueError(f'Unknown Phase E model {variant}')
    model=EquivariantPolicy() if variant=='EQ' else ContextualEQ(variant)
    model.actions=n
    return model
