import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .env import OBS_WIDTH
from .memory import RewardSurprise, TriggerConfig

GRU_WIDTH = 61


WIDTH, HEADS, LAYERS = 32, 2, 2
def positions(length, start=0):
    frequency = torch.exp(-math.log(10000.) * torch.arange(0, WIDTH, 2) / WIDTH)
    angle = torch.arange(start, start + length)[:, None] * frequency
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_attention = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.projection = nn.Linear(WIDTH, WIDTH)
        self.norm_feedforward = nn.LayerNorm(WIDTH)
        self.feedforward = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, x, cache=None, t=0):
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.norm_attention(x)).reshape(batch, length, 3, HEADS, WIDTH // HEADS).permute(
            2, 0, 3, 1, 4).unbind(0)
        if cache is not None:
            cached_k, cached_v = cache
            cached_k[:, :, t:t+1] = k
            cached_v[:, :, t:t+1] = v
            k, v = cached_k[:, :, :t+1], cached_v[:, :, :t+1]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        h = x + self.projection(a.transpose(1, 2).reshape(batch, length, WIDTH))
        return h + self.feedforward(self.norm_feedforward(h))


class Encoder(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.embed = nn.Linear(inputs, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.register_buffer('position', positions(61), persistent=False)

    def forward(self, tokens, caches=None, t=0):
        length = tokens.shape[1]
        p = self.position[t:t+length] if t+length <= len(self.position) else positions(length, t)
        x = self.embed(tokens) + p
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches is not None else None, t)
        return self.norm(x)

    def cache(self, batch, horizon=60):
        shape = (batch, HEADS, horizon+1, WIDTH // HEADS)
        return tuple((torch.empty(shape), torch.empty(shape)) for _ in self.blocks)


@dataclass
class Stream:
    actor_cache: tuple
    critic_cache: tuple
    previous: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    surprise: RewardSurprise
    event_query: torch.Tensor
    event_index: torch.Tensor
    time: int = 0
    context: torch.Tensor | None = None
    value: torch.Tensor | None = None
    actor_context: torch.Tensor | None = None
    pin_mask: torch.Tensor | None = None
    pin_keys: torch.Tensor | None = None
    pin_values: torch.Tensor | None = None


class AttentionPolicy(nn.Module):
    def __init__(self, model, actions=3, observation_width=None):
        super().__init__()
        if model not in ('T0', 'T2-LPQ', 'T2-LA'):
            raise ValueError(model)
        self.kind = model
        self.candidate = model == 'T2-LA'
        self.actions = actions
        self.observation_width = actions+1 if observation_width is None else observation_width
        # Observations provide the executed action and reward, with reward last.
        self.token_width = 2*self.observation_width+1
        self.actor = Encoder(self.token_width)
        self.critic = Encoder(self.token_width)
        self.value = nn.Linear(WIDTH, 1)
        if model == 'T0':
            self.fixed = nn.Linear(WIDTH, actions)
        else:
            self.query = (nn.Sequential(nn.Linear(WIDTH+actions, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH))
                          if self.candidate else nn.Linear(WIDTH, WIDTH))
            self.key = nn.Linear(WIDTH, WIDTH)
            self.experience_value = nn.Linear(WIDTH, WIDTH)
            self.hyper = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh(),
                                       nn.Linear(WIDTH, (1 if self.candidate else actions)*(WIDTH+1)))
        self.local = (nn.Sequential(nn.Linear(self.observation_width+1, WIDTH), nn.LayerNorm(WIDTH))
                      if model != 'T0' else None)
        self.pin = nn.Linear(WIDTH+1, WIDTH) if model != 'T0' else None
        if self.candidate:
            self.register_buffer('action_codes', torch.eye(actions), persistent=False)

    def tokens(self, raw):
        raw = raw.transpose(0, 1)
        prev = F.pad(raw, (0, 0, 1, 0))[:, :-1]
        events = F.pad(torch.cat((prev, raw), -1), (0, 1), value=1.)
        return F.pad(events, (0, 0, 1, 0))

    def query_local(self, h):
        if not self.candidate:
            return self.query(h)
        state = h.unsqueeze(-2).expand(*h.shape[:-1], self.actions, WIDTH)
        codes = self.action_codes.expand(*h.shape[:-1], self.actions, self.actions)
        return self.query(torch.cat((state, codes), -1))

    @staticmethod
    def _surprises(tokens):
        stats = RewardSurprise(tokens.shape[0], TriggerConfig())
        flags = [torch.zeros(tokens.shape[0], dtype=torch.bool)]
        magnitudes = [tokens.new_zeros(tokens.shape[0])]
        for reward in tokens[:, 1:, -2].unbind(1):
            event, residual, threshold = stats.observe(reward)
            flags.append(event)
            magnitudes.append(2*residual/threshold)
        return torch.stack(flags, 1), torch.stack(magnitudes, 1)

    def _read_memory(self, q, k, v, allowed, method, mask, pins=None, separate=False):
        if self.candidate:
            batch, steps, actions, width = q.shape
            allowed = allowed.expand(batch, steps, k.shape[1]).repeat_interleave(actions, dim=1)
            if mask is not None:
                mask = mask.expand(batch, steps, k.shape[1]).repeat_interleave(actions, dim=1)
            z, weights = self._read_flat(q.reshape(batch, steps*actions, width), k, v,
                                         allowed, method, mask, pins, separate)
            return z.reshape(batch, steps, actions, width), weights.reshape(batch, steps, actions, -1)
        return self._read_flat(q, k, v, allowed, method, mask, pins, separate)

    def _read_flat(self, q, k, v, allowed, method, mask, pins, separate):
        if pins is None or method == 'pins_off':
            return self.read(q, k, v, allowed, method, mask)
        pin_mask, pin_k, pin_v = pins
        allowed = allowed if mask is None else allowed & mask
        if method == 'last':
            ids = torch.arange(k.shape[1])
            last = torch.where(allowed, ids, -1).amax(-1, keepdim=True)
            allowed = allowed & (ids == last)
            method = 'normal'
        pin_allowed = allowed & pin_mask[:, None, :]
        context, weights = self.read(q, torch.cat((k, pin_k), 1), torch.cat((v, pin_v), 1),
                                     torch.cat((allowed.expand_as(pin_allowed), pin_allowed), -1), method)
        ordinary, companion = weights.split(k.shape[1], dim=-1)
        return context, weights if separate else ordinary + companion

    def read(self, q, k, v, allowed, method='normal', mask=None):
        allowed = allowed if mask is None else allowed & mask
        scores = q @ k.transpose(-1, -2) / math.sqrt(WIDTH)
        if method == 'uniform':
            scores = torch.zeros_like(scores)
        if method == 'last':
            positions = torch.arange(k.shape[1])
            last = torch.where(allowed, positions, -1).amax(-1, keepdim=True)
            allowed = allowed & (positions == last)
        weights = scores.masked_fill(~allowed, -torch.inf)
        weights = torch.where(allowed.any(-1, keepdim=True), weights, 0.).softmax(-1).masked_fill(~allowed, 0.)
        z = weights @ v
        if method == 'zero':
            z = torch.zeros_like(z)
        return z, weights

    def generated(self, z):
        params = self.hyper(z)
        return params if self.candidate else params.reshape(*z.shape[:-1], self.actions, WIDTH+1)

    def act(self, h, z=None, head_override=None):
        if self.kind == 'T0':
            return self.fixed(h)
        params = self.generated(z) if head_override is None else head_override
        return (params[..., :-1]*h.unsqueeze(-2)).sum(-1)+params[..., -1]

    def actor_inputs(self, raw, steps, suppress=False):
        tokens = self.tokens(raw)
        encoded = self.actor(tokens)
        h = self.local(tokens[:, steps, self.observation_width:])
        return h, self.query_local(h), torch.zeros(h.shape[:2], dtype=torch.long), tokens, encoded

    def _memory(self, tokens, encoded, method, pin_order=None):
        pins = None
        if self.pin is not None and method != 'pins_off':
            flags, magnitude = self._surprises(tokens)
            pin_source = encoded
            if pin_order is not None:
                # Change the positional signal of the pin while preserving its observed event.
                position = self.actor.position[:encoded.shape[1]]
                pin_source = encoded + (position[pin_order] - position) * flags[..., None]
            pin = self.pin(torch.cat((pin_source, magnitude[..., None]), -1))
            pins = (flags, self.key(pin), self.experience_value(pin))
        return self.key(encoded), self.experience_value(encoded), pins

    def read_prefix(self, raw, lengths, q, *, method='normal', pin_order=None, eligible=None):
        """Read one raw, potentially replaced prefix per recipient query."""
        tokens = self.tokens(raw)
        k, v, pins = self._memory(tokens, self.actor(tokens), method, pin_order)
        ids = torch.arange(tokens.shape[1])
        allow = (ids > 0) & (ids <= lengths[:, None])
        if eligible is not None:
            allow = allow & eligible
        return self._read_memory(q, k, v, allow[:, None], method, None, pins)

    def features(self, raw, steps, *, method='normal', mask=None, suppress=False):
        if self.kind == 'T0':
            return self.actor(self.tokens(raw))[:, steps], None, None, None
        h, q, event, tokens, encoded = self.actor_inputs(raw, steps, suppress)
        ids = torch.arange(tokens.shape[1])
        allowed = ((ids > 0)[None, :] & (ids[None, :] <= steps[:, None])).unsqueeze(0)
        k, v, pins = self._memory(tokens, encoded, method)
        z, weights = self._read_memory(q, k, v, allowed, method, mask, pins)
        return h, z, weights, event

    def mask_context(self, z, enabled):
        return z * (enabled[..., None, None] if self.candidate else enabled[..., None])

    def forward(self, raw, steps, *, gate=None, chosen=None, memory_enabled=None):
        h, z, weights, event = self.features(raw, steps)
        if z is not None and memory_enabled is not None:
            z = self.mask_context(z, memory_enabled.T)
        values = self.value(self.critic(self.tokens(raw))[:, steps])[..., 0].T
        meta = {} if weights is None else {'attention':weights.transpose(0, 1), 'event':event.T}
        return self.act(h, z).transpose(0, 1), values, meta

    def hidden_init(self, batch, horizon=60):
        state = Stream(self.actor.cache(batch,horizon), self.critic.cache(batch,horizon),
                       torch.zeros(batch, self.observation_width),
                       torch.zeros(batch, horizon+1, WIDTH), torch.zeros(batch, horizon+1, WIDTH),
                       RewardSurprise(batch,TriggerConfig()), torch.zeros(batch, WIDTH),
                       torch.zeros(batch, dtype=torch.long))
        if self.pin is not None:
            state.pin_mask = torch.zeros(batch, horizon+1, dtype=torch.bool)
            state.pin_keys = torch.zeros_like(state.keys)
            state.pin_values = torch.zeros_like(state.values)
        self._encode(torch.zeros(batch, self.token_width), state)
        return state

    def _encode(self, token, state):
        t = state.time
        state.context = self.actor(token[:, None], state.actor_cache, t)[:, 0]
        state.actor_context = (state.context if self.local is None else
                               self.local(token[:, self.observation_width:]))
        state.value = self.value(self.critic(token[:, None], state.critic_cache, t)[:, 0])[:, 0]
        if self.kind != 'T0':
            state.keys[:, t] = self.key(state.context)
            state.values[:, t] = self.experience_value(state.context)

    def hidden_update(self, obs, hidden):
        token = torch.cat((hidden.previous, obs, torch.ones_like(obs[:, :1])), -1)
        hidden.time += 1
        self._encode(token, hidden)
        if self.pin is not None:
            event, residual, threshold = hidden.surprise.observe(obs[:, -1])
            magnitude = (2*residual/threshold)[:, None]
            pin = self.pin(torch.cat((hidden.context, magnitude), -1))
            hidden.pin_mask[:, hidden.time] = event
            hidden.pin_keys[:, hidden.time] = self.key(pin)
            hidden.pin_values[:, hidden.time] = self.experience_value(pin)
        hidden.previous = obs
        return hidden

    def step(self, raw, hidden, *, gate=None, memory_enabled=None, method='normal', mask=None,
             suppress=False, z_override=None, head_override=None, details=False):
        h = hidden.actor_context[:, None]
        value = hidden.value[None]
        if self.kind == 'T0':
            return self.act(h).transpose(0, 1), value, {}
        q = self.query_local(h)
        stop = hidden.time+1
        allowed = (torch.arange(stop) > 0)[None, None]
        pins = (None if self.pin is None else
                (hidden.pin_mask[:, :stop], hidden.pin_keys[:, :stop], hidden.pin_values[:, :stop]))
        z, weights = self._read_memory(q, hidden.keys[:, :stop], hidden.values[:, :stop], allowed, method, mask,
                                       pins, separate=details)
        if z_override is not None:
            z = z_override
        if memory_enabled is not None:
            z = self.mask_context(z, memory_enabled.T)
        logits = self.act(h,z,head_override)
        paired = weights[..., :stop] + weights[..., stop:] if weights.shape[-1] == 2*stop else weights
        attention = paired.mean(-2) if self.candidate else paired
        meta = dict(attention=attention.transpose(0,1),h=h,z=z,event=hidden.event_index,q=q)
        if details:
            meta.update(read_weights=weights, pin_mask=None if pins is None else pins[0])
        return logits.transpose(0,1),value,meta

    def optimize(self):
        critic = [*self.critic.parameters(), *self.value.parameters()]
        excluded = {id(p) for p in critic}
        return torch.optim.Adam([dict(params=[p for p in self.parameters() if id(p) not in excluded],lr=1e-4),
                                 dict(params=critic,lr=3e-4)])


class RelativeBlock(Block):
    def __init__(self):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(HEADS,3))

    def attention_bias(self,relations,t):
        return self.bias[:,relations].permute(1,0,2,3)

    def forward(self,x,relations,visible,cache=None,t=0):
        batch,length,_=x.shape
        q,k,v=self.qkv(self.norm_attention(x)).reshape(batch,length,3,HEADS,WIDTH//HEADS).permute(
            2,0,3,1,4).unbind(0)
        if cache is not None:
            ck,cv=cache
            ck[:,:,t:t+length]=k
            cv[:,:,t:t+length]=v
            k,v=ck[:,:,:t+length],cv[:,:,:t+length]
        mask=self.attention_bias(relations,t).masked_fill(~visible[:,None],-torch.inf)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        hidden=x+self.projection(a.transpose(1,2).reshape(batch,length,WIDTH))
        return hidden+self.feedforward(self.norm_feedforward(hidden))


class RelativeEncoder(Encoder):
    def __init__(self):
        super().__init__(3)
        self.blocks=nn.ModuleList(RelativeBlock() for _ in range(LAYERS))

    def position_signal(self,t,length):
        return self.position[t:t+length] if t+length<=len(self.position) else positions(length,t)

    def forward(self,tokens,ids,caches=None,t=0):
        batch,actions,length,_=tokens.shape
        queries=ids[:,t:t+length,None]
        keys=ids[:,None,:]
        real=(queries>=0)&(keys>=0)
        relations=torch.where(real,(queries==keys).long(),2)
        indices=torch.arange(ids.shape[1])
        causal=indices[None,:]<=torch.arange(t,t+length)[:,None]
        visible=causal[None]&((ids>=0)|(indices==0))[:,None,:]
        relations=relations.repeat_interleave(actions,0)
        visible=visible.repeat_interleave(actions,0)
        x=self.embed(tokens.reshape(batch*actions,length,3))+self.position_signal(t,length)
        for i,block in enumerate(self.blocks):
            x=block(x,relations,visible,None if caches is None else caches[i],t)
        return self.norm(x).reshape(batch,actions,length,WIDTH)


@dataclass
class RelativeStream:
    actor_cache: tuple
    critic_cache: tuple
    previous: torch.Tensor
    actions: torch.Tensor
    relative: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    pin_keys: torch.Tensor
    pin_values: torch.Tensor
    pin_mask: torch.Tensor
    surprise: RewardSurprise
    value: torch.Tensor
    time: int=0
    context: torch.Tensor | None=None


class EquivariantPolicy(AttentionPolicy):
    def __init__(self):
        super().__init__('T2-LA',4,observation_width=OBS_WIDTH)
        self.kind='T2-LA-EQ'
        del self.action_codes
        self.actor=RelativeEncoder()
        self.local=nn.Sequential(nn.Linear(3,WIDTH),nn.LayerNorm(WIDTH))
        self.query=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,WIDTH))

    def relative_tokens(self,raw):
        data=F.pad(raw.transpose(0,1),(0,0,1,0))
        primitive=data[...,:self.actions]
        valid=primitive.any(-1)
        ids=primitive.argmax(-1).masked_fill(~valid,-1)
        reward=data[...,-1]*valid
        tokens=torch.stack((primitive.transpose(1,2),reward[:,None].expand(-1,self.actions,-1),
                            valid[:,None].expand(-1,self.actions,-1).float()),-1)
        return tokens,ids

    def actor_inputs(self,raw,steps,suppress=False):
        relative,ids=self.relative_tokens(raw)
        encoded=self.actor(relative,ids)
        h=self.local(relative[:,:,steps]).transpose(1,2)
        return h,self.query(h),torch.zeros(h.shape[:2],dtype=torch.long),self.tokens(raw),encoded

    def _memory(self,tokens,encoded,method,pin_order=None):
        pins=None
        if self.pin is not None and method!='pins_off':
            flags,mag=self._surprises(tokens)
            payload=encoded
            if pin_order is not None:
                p=self.actor.position[:encoded.shape[2]]
                payload=encoded+(p[pin_order]-p)*flags[:,None,:,None]
            pin=self.pin(torch.cat((payload,mag[:,None,:,None].expand(-1,self.actions,-1,-1)),-1))
            pins=(flags,self.key(pin),self.experience_value(pin))
        return self.key(encoded),self.experience_value(encoded),pins

    def _read_memory(self,q,k,v,allowed,method,mask,pins=None,separate=False):
        batch,steps,actions,width=q.shape
        length=k.shape[2]
        flat=q.transpose(1,2).reshape(batch*actions,steps,width)
        allowed=allowed.expand(batch,steps,length).repeat_interleave(actions,0)
        if mask is not None:
            mask=mask.expand(batch,steps,length).repeat_interleave(actions,0)
        if pins is not None:
            flags,pk,pv=pins
            pins=(flags.repeat_interleave(actions,0),pk.flatten(0,1),pv.flatten(0,1))
        z,w=self._read_flat(flat,k.flatten(0,1),v.flatten(0,1),allowed,method,mask,pins,separate)
        return z.reshape(batch,actions,steps,width).transpose(1,2),w.reshape(batch,actions,steps,-1).transpose(1,2)

    def read_prefix(self,raw,lengths,q,*,method='normal',pin_order=None,eligible=None):
        relative,ids=self.relative_tokens(raw)
        k,v,pins=self._memory(self.tokens(raw),self.actor(relative,ids),method,pin_order)
        allowed=(torch.arange(ids.shape[1])<=lengths[:,None])&(ids>=0)
        if eligible is not None:
            allowed=allowed&eligible
        return self._read_memory(q,k,v,allowed[:,None],method,None,pins)

    def features(self,raw,steps,*,method='normal',mask=None,suppress=False):
        h,q,events,tokens,encoded=self.actor_inputs(raw,steps,suppress)
        valid=tokens[...,self.observation_width:self.observation_width+self.actions].any(-1)
        allowed=(torch.arange(tokens.shape[1])<=steps[:,None])[None]&valid[:,None]
        k,v,pins=self._memory(tokens,encoded,method)
        z,w=self._read_memory(q,k,v,allowed,method,mask,pins)
        return h,z,w,events

    def act(self,h,z,head_override=None):
        params=self.generated(z) if head_override is None else head_override
        return (params[...,:-1]*h).sum(-1)+params[...,-1]

    def hidden_init(self,batch,horizon=60):
        length=horizon+1
        keys=torch.zeros(batch,self.actions,length,WIDTH)
        raw=torch.zeros(batch,self.observation_width)
        relative=torch.zeros(batch,self.actions,1,3)
        actions=torch.full((batch,length),-1,dtype=torch.long)
        ac=self.actor.cache(batch*self.actions,horizon)
        self.actor(relative,actions[:,:1],ac)
        cc=self.critic.cache(batch,horizon)
        value=self.value(self.critic(torch.zeros(batch,1,self.token_width),cc))[:,0,0]
        return RelativeStream(ac,cc,raw,actions,relative,keys,keys.clone(),keys.clone(),keys.clone(),
                              torch.zeros(batch,length,dtype=torch.bool),RewardSurprise(batch,TriggerConfig()),value)

    def hidden_update(self,obs,hidden):
        hidden.time+=1
        t=hidden.time
        action=obs[:,:self.actions]
        valid=action.any(-1)
        hidden.actions[:,t]=action.argmax(-1).masked_fill(~valid,-1)
        reward=obs[:,-1]
        hidden.relative=torch.stack((action,(reward*valid)[:,None].expand(-1,self.actions),
                                     valid[:,None].expand(-1,self.actions).float()),-1)[:,:,None]
        enc=self.actor(hidden.relative,hidden.actions[:,:t+1],hidden.actor_cache,t)[:,:,0]
        self.store_context(hidden,enc,valid)
        hidden.keys[:,:,t]=self.key(enc)
        hidden.values[:,:,t]=self.experience_value(enc)
        if self.pin is not None:
            flag,residual,threshold=hidden.surprise.observe(reward)
            mag=(2*residual/threshold)[:,None,None].expand(-1,self.actions,1)
            pin=self.pin(torch.cat((enc,mag),-1))
            hidden.pin_mask[:,t]=flag&valid
            hidden.pin_keys[:,:,t]=self.key(pin)
            hidden.pin_values[:,:,t]=self.experience_value(pin)
        token=torch.cat((hidden.previous,obs,torch.ones_like(obs[:,:1])),-1)
        hidden.value=self.value(self.critic(token[:,None],hidden.critic_cache,t))[:,0,0]
        hidden.previous=obs
        return hidden

    def store_context(self,hidden,encoded,valid):
        pass

    def stream_read_inputs(self,hidden,query_context=True,score_context=True,context_override=None):
        h=self.local(hidden.relative.transpose(1,2))
        return h,self.query(h)

    def step(self,raw,hidden,*,gate=None,memory_enabled=None,method='normal',mask=None,
             suppress=False,z_override=None,head_override=None,details=False,
             query_context=True,score_context=True,context_override=None):
        h,q=self.stream_read_inputs(hidden,query_context,score_context,context_override)
        stop=hidden.time+1
        allowed=(hidden.actions[:,:stop]>=0)[:,None]
        pins=None if self.pin is None else (
            hidden.pin_mask[:,:stop],hidden.pin_keys[:,:,:stop],hidden.pin_values[:,:,:stop])
        z,w=self._read_memory(q,hidden.keys[:,:,:stop],hidden.values[:,:,:stop],allowed,method,mask,
                              pins,separate=details)
        if z_override is not None:
            z=z_override
        if memory_enabled is not None:
            z=self.mask_context(z,memory_enabled.T)
        timeline=w[...,:stop]+w[...,stop:] if w.shape[-1]==2*stop else w
        meta=dict(attention=timeline.mean(-2).transpose(0,1),h=h,z=z,q=q,
                  event=torch.zeros(h.shape[0],dtype=torch.long))
        if details:
            meta.update(read_weights=w,pin_mask=None if pins is None else pins[0])
        return self.act(h,z,head_override).transpose(0,1),hidden.value[None],meta


VARIANTS=('EQ-GRU','EQ-Last','EQ-NoPin','EQ-SharedKV','EQ-LocalScore')


class MemoryVariant(EquivariantPolicy):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='EQ-NoPin':
            self.pin=None

    def _read_memory(self,q,k,v,allowed,method,mask,pins=None,separate=False):
        if self.kind=='EQ-SharedKV':
            k=k.mean(1,keepdim=True).expand_as(k)
            v=v.mean(1,keepdim=True).expand_as(v)
            if pins is not None:
                active,pk,pv=pins
                pins=(active,pk.mean(1,keepdim=True).expand_as(pk),pv.mean(1,keepdim=True).expand_as(pv))
        return super()._read_memory(q,k,v,allowed,method,mask,pins,separate)

    def features(self,raw,steps,**kwargs):
        h,z,w,event=super().features(raw,steps,**kwargs)
        if self.kind=='EQ-LocalScore':
            relative,_=self.relative_tokens(raw)
            h=self.score_local(relative[:,:,steps]).transpose(1,2)
        return h,z,w,event

    def score_local(self,relative):
        return self.local(torch.cat((torch.zeros_like(relative[...,:1]),relative[...,1:]),-1))

    def step(self,raw,hidden,**kwargs):
        logits,value,meta=super().step(raw,hidden,**kwargs)
        if self.kind=='EQ-LocalScore':
            h=self.score_local(hidden.relative.transpose(1,2))
            meta['h']=h
            logits=self.act(h,meta['z'],kwargs.get('head_override')).transpose(0,1)
        return logits,value,meta


class CandidateGRU(nn.Module):
    def __init__(self,width=58):
        super().__init__()
        self.width=width
        self.update=nn.GRUCell(3+width,width)
        self.project=nn.Sequential(nn.Linear(width,WIDTH),nn.LayerNorm(WIDTH))

    def advance(self,tokens,previous):
        n,k,_=tokens.shape
        # Grouping the opponents symmetrically keeps candidate labels out of recurrence.
        others=(previous.sum(1,keepdim=True)-previous)/(k-1)
        inputs=torch.cat((tokens,others),-1).flatten(0,1)
        return self.update(inputs,previous.flatten(0,1)).reshape(n,k,-1)

    def forward(self,tokens):
        state=tokens.new_zeros(tokens.shape[0],tokens.shape[1],self.width)
        output=[]
        for token in tokens.unbind(2):
            fresh=self.advance(token,state)
            state=torch.where(token[...,2:3].bool(),fresh,state)
            output.append(state)
        return self.project(torch.stack(output,2))


@dataclass
class SummaryStream:
    cache: tuple | None
    critic: tuple
    last: torch.Tensor
    labels: torch.Tensor | None
    recurrent: torch.Tensor | None
    relative: torch.Tensor
    z: torch.Tensor
    value: torch.Tensor
    time: int=0


class SummaryPolicy(EquivariantPolicy):
    """No experience slot lookup. Read a recurrent state or a causal summary."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.pin=None
        del self.query,self.key,self.experience_value
        if kind=='EQ-GRU':
            self.actor=CandidateGRU()
            self.fixed=nn.Linear(WIDTH,1)
            del self.hyper,self.local
        else:
            self.summary=nn.Linear(WIDTH,WIDTH)

    @property
    def recurrent(self):
        return self.kind=='EQ-GRU'

    def features(self,raw,steps,**kwargs):
        relative,ids=self.relative_tokens(raw)
        if self.recurrent:
            z=self.actor(relative)[:,:,steps].transpose(1,2)
            return z,z,None,None
        z=self.summary(self.actor(relative,ids)[:,:,steps]).transpose(1,2)
        h=self.local(relative[:,:,steps]).transpose(1,2)
        return h,z,None,None

    def generated(self,z):
        if self.recurrent:
            return torch.cat((self.fixed.weight[0],self.fixed.bias)).expand(*z.shape[:-1],-1)
        return super().generated(z)

    def act(self,h,z,head_override=None):
        if self.recurrent:
            return self.fixed(z)[...,0]
        return super().act(h,z,head_override)

    def hidden_init(self,batch,horizon=60):
        raw=torch.zeros(batch,self.observation_width)
        relative=torch.zeros(batch,self.actions,1,3)
        cache=labels=recurrent=None
        if self.recurrent:
            recurrent=torch.zeros(batch,self.actions,self.actor.width)
            z=self.actor.project(recurrent)
        else:
            cache=self.actor.cache(batch*self.actions,horizon)
            labels=torch.full((batch,horizon+1),-1,dtype=torch.long)
            z=self.summary(self.actor(relative,labels[:,:1],cache)[:,:,0])
        critic=self.critic.cache(batch,horizon)
        value=self.value(self.critic(torch.zeros(batch,1,self.token_width),critic))[:,0,0]
        return SummaryStream(cache,critic,raw,labels,recurrent,relative,z,value)

    def hidden_update(self,obs,hidden):
        hidden.time+=1
        t=hidden.time
        a=obs[:,:self.actions]
        valid=a.any(-1)
        r=obs[:,-1]*valid
        relative=torch.stack((a,r[:,None].expand(-1,self.actions),valid[:,None].expand(-1,self.actions).float()),-1)
        hidden.relative=relative[:,:,None]
        if self.recurrent:
            fresh=self.actor.advance(relative,hidden.recurrent)
            hidden.recurrent=torch.where(valid[:,None,None],fresh,hidden.recurrent)
            hidden.z=self.actor.project(hidden.recurrent)
        else:
            hidden.labels[:,t]=a.argmax(-1).masked_fill(~valid,-1)
            enc=self.actor(hidden.relative,hidden.labels[:,:t+1],hidden.cache,t)
            hidden.z=self.summary(enc[:,:,0])
        token=torch.cat((hidden.last,obs,torch.ones_like(obs[:,:1])),-1)
        hidden.value=self.value(self.critic(token[:,None],hidden.critic,t))[:,0,0]
        hidden.last=obs
        return hidden

    def step(self,raw,hidden,*,memory_enabled=None,z_override=None,head_override=None,**kwargs):
        z=hidden.z[:,None] if z_override is None else z_override
        if memory_enabled is not None:
            z=self.mask_context(z,memory_enabled.T)
        h=z if self.recurrent else self.local(hidden.relative.transpose(1,2))
        return self.act(h,z,head_override).transpose(0,1),hidden.value[None],dict(h=h,z=z)


def build_variant(kind):
    if kind in ('EQ-GRU','EQ-Last'):
        return SummaryPolicy(kind)
    return MemoryVariant(kind)


class RecurrentEncoder(nn.Module):
    """Match the projected memory width and nearly match the Transformer parameter count."""

    def __init__(self, inputs):
        super().__init__()
        self.gru=nn.GRU(inputs,GRU_WIDTH,batch_first=True)
        self.project=nn.Linear(GRU_WIDTH,WIDTH)
        self.norm=nn.LayerNorm(WIDTH)

    def cache(self,batch,horizon=60):
        return [None]

    def forward(self, tokens, caches=None, t=0):
        h,following=self.gru(tokens,None if caches is None else caches[0])
        if caches is not None:
            caches[0]=following
        return self.norm(self.project(h))


def build(model, seed=11):
    torch.manual_seed(seed)
    if model == 'EQ':
        return EquivariantPolicy()
    if model in VARIANTS:
        return build_variant(model)
    base = {'GRU': 'T0', 'GRU-LPQ': 'T2-LPQ', 'LA-Paired': 'T2-LA'}.get(model, model)
    net = AttentionPolicy(base, 4, observation_width=OBS_WIDTH)
    if model in ('GRU', 'GRU-LPQ'):
        net.actor = RecurrentEncoder(net.token_width)
    if model == 'GRU':
        net.critic = RecurrentEncoder(net.token_width)
    return net
