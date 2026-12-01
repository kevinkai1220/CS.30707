import torch

from .env import model_observation, replay
from .extensions.chunking import sequences


def observations(episodes, actions, *, decoy_enabled=True):
    rows = [[row[2] if decoy_enabled or row[1] else -1
             for row in replay(ep, moves.tolist())] for ep, moves in zip(episodes, actions.T)]
    return model_observation(actions, torch.tensor(rows).T)



def all_plan_logp(net, h, z, base):
    count, actions = base.shape
    if net.spec.decoder == 'joint':
        return net.joint_logp(h,z,base)
    table = sequences(actions, net.spec.plan)
    width = len(table)
    plan = table.repeat(count,1)
    expanded = [x.repeat_interleave(width, dim=0) for x in (h,z,base)]
    duration = torch.full((len(plan),), net.spec.plan)
    return net.likelihood(*expanded,plan,duration)[0].reshape(count,width)


def phase_f_probability(net,prefix,eps):
    target=torch.tensor([[ord(a)-65 for a in e.start.edges[0][0]] for e in eps])
    tape=torch.cat((prefix,target.T))
    raw=observations(eps,tape)
    h,z,_,_=net.features(raw,torch.arange(len(prefix),len(tape)))
    base=net.act(h,z); length=target.shape[1]
    initial=torch.ones(len(eps)); cumulative=[initial]
    for limit in range(1,length+1):
        if net.spec.interruption!='learned':
            value=initial.clone()
            for t in range(0,limit,net.spec.execute):
                k=min(net.spec.execute,limit-t)
                edited=torch.zeros(len(eps),net.spec.plan,dtype=torch.long)
                edited[:,:k]=target[:,t:t+k]
                chosen,_=net.likelihood(h[:,t],z[:,t],base[:,t],edited,torch.full((len(eps),),k))
                value*=chosen.exp()
        else:
            recent=net.contextual_states(raw)[:,len(prefix):]
            table=sequences(4,net.spec.plan); width=len(table)
            plan=table.repeat(len(eps),1)
            after=[None]*limit+[initial]
            for t in reversed(range(limit)):
                mass=all_plan_logp(net,h[:,t],z[:,t],base[:,t]).exp()
                total=torch.zeros_like(initial)
                for j in range(1,min(net.spec.execute,limit-t)+1):
                    mass*=target[:,t+j-1,None]==table[None,:,j-1]
                    if t+j==limit or j==net.spec.execute:
                        total+=mass.sum(1)*after[t+j]
                        break
                    logit=net.stop_logit(h[:,t+j].repeat_interleave(width,0),z[:,t+j].repeat_interleave(width,0),
                                         recent[:,t+j].repeat_interleave(width,0),plan,torch.full((len(plan),),j))
                    p=logit.reshape(len(eps),width).sigmoid()
                    total+=(mass*p).sum(1)*after[t+j]
                    mass*=1-p
                after[t]=total
            value=after[0]
        cumulative.append(value)
    return torch.stack([q/p.clamp_min(1e-30) for p,q in zip(cumulative,cumulative[1:])],dim=1),cumulative[-1]
