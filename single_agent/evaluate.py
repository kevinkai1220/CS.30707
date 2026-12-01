import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
from unittest.mock import patch

import torch

from .analysis import observations, phase_f_probability
from .env import Batch, Episode, RULES, noise, task
from .extensions import contextual, chunking, chunk_rollout, persistent, persistent_rollout
from .extensions.oracle import oracle_pair
from .extensions.reproduction import conditioned_mc, lookup, suffix_table, teacher_context
from .models import build
from .ppo import collect

ROOT = Path(__file__).resolve().parent


def checkpoint_model(name, checkpoint, seed):
    if name == 'Uniform':
        return None
    if name in contextual.VARIANTS:
        net = contextual.build(name, seed)
    elif name in chunking.SPECS and name != 'EQ':
        net = chunking.build(name, seed)
    elif name in (*persistent.PRIMARY, persistent.CONTROL):
        net = persistent.build(name, seed)
    else:
        net = build(name, seed)
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return net.eval()


def evaluation_bank(env, bank, chunk=0, *, no_decoy=False):
    if env == 'E1':
        filename = 'e1_phase_d.json' if bank=='phase-d' else 'e1_development.json'
        items = json.loads((ROOT/'results'/filename).read_text())
        if bank=='phase-d':
            draws = noise(258903,4,(60,len(items)))
        else:
            seeds = [row['draw_seed'] for row in items]
            draws = torch.stack([torch.rand(60, generator=torch.Generator().manual_seed(r)) for r in seeds], 1)
        episodes = [Episode(task(row['rule']), row['decoy']) for row in items]
        prefix = torch.tensor([row['success_no_decoy' if no_decoy else 'success'] for row in items]).T
        return episodes, draws, prefix, items
    draws = noise(982649 if bank=='fresh256' else 894701, chunk if bank=='fresh256' else 72, (60,16)).repeat(1,12)
    if bank == 'identifiable6':
        items = json.loads((ROOT/'results/e0_identifiable.json').read_text())
    else:
        items = [dict(rule=r,decoy=j%4,success=[0]*4+[ord(x)-65 for x in r])
                 for r in RULES for j in range(16)]
    episodes = [Episode(task(row['rule']), row['decoy']) for row in items]
    return episodes, draws, torch.tensor([row['success'] for row in items]).T, items


def episode_metrics(data, release, *, count_from_release=False):
    hit = data['hit']
    turns = torch.arange(1, len(hit)+1)[:, None]
    first = torch.where(hit.any(0), hit.long().argmax(0)+1, len(hit)+1)
    free = turns>release
    after = free if count_from_release and release else (turns>first) & free
    late_start = max(6,release) if count_from_release else 6
    free_success = hit & free
    free_hits = free_success.sum(0)
    opportunities = ((data['state']==0) & after & (turns<len(hit))).sum(0)
    if count_from_release and release:
        first_free = torch.where(free_hits>0, free_success.long().argmax(0)+1, len(hit)+1)
        timing = dict(first_free_hit=first_free)
    else:
        timing = dict(first_hit=first,F12=first<=12,F60=first<=60)
    return timing | dict(net_return=data['reward'].sum(0),free_return=(data['reward']*free).sum(0),
                free_hits=free_hits,late_hits=hit[late_start:].sum(0),
                repeats=(hit&after).sum(0),
                opportunities=opportunities)


@torch.inference_mode()
def evaluate(net, episode_list, draws, prefix, items, args):
    batch = Batch(episode_list, decoy_enabled=not args.no_decoy)
    release = 0 if prefix is None else len(prefix)
    persistent_model = isinstance(net, persistent.PlanEQ)
    chunk_model = isinstance(net, chunking.ChunkEQ) and not persistent_model
    incoming = None
    donor = None
    if args.intervention in ('donor','identity_sham'):
        donor_episodes = [Episode(task(row['donor_rule']),row['decoy']) for row in items]
        donor = (observations(episode_list,prefix) if args.intervention=='identity_sham' else
                 observations(donor_episodes,torch.tensor([row['donor'] for row in items]).T))
    if args.oracle != 'empty':
        if not persistent_model or prefix is None or net.plan_kind == persistent.CONTROL:
            raise ValueError('Oracle plans use forced-prefix persistent/refine evaluation')
        if args.oracle == 'no-success-correct':
            prefix = torch.tensor([row['no_success'] for row in items]).T
        incoming = torch.stack([oracle_pair(e,0)[1 if args.oracle=='incorrect' else 0]
                                for e in episode_list])

    paired_baseline = None
    if args.bank=='identifiable6' and release:
        paired_baseline = collect(net,batch,draws[:release+1],prefix=prefix,native=True)['policy'][release]
    if args.intervention == 'position_zero':
        original = net.actor.position_signal
        mask_position = patch.object(net.actor, 'position_signal',
                                     side_effect=lambda t,n: torch.zeros_like(original(t,n)))
    else:
        mask_position = nullcontext()

    with mask_position:
        if persistent_model:
            def hook(t,old,state):
                if t == release:
                    assert not state.any(), 'oracle witness must release into reset'
                    return incoming
                return old
            data = persistent_rollout.collect(net,batch,draws,prefix=prefix,
                    plan_hook=hook if incoming is not None else None,
                    memory='zero' if args.intervention=='zero' else 'normal')
        elif chunk_model:
            intervention = {'real':'normal','success_mask':'success_memory_mask'}.get(args.intervention,args.intervention)
            data = chunk_rollout.collect(net,batch,draws,prefix=prefix,intervention=intervention)
        else:
            arm = 'donor' if args.intervention=='identity_sham' else args.intervention
            data = collect(net,batch,draws,prefix=prefix,intervention=arm,donor=donor,native=args.env=='E0')

        values = episode_metrics(data,release,count_from_release=args.env=='E1')
        turns = torch.arange(1,len(draws)+1)[:,None]
        learned = turns > (release if release else values['first_hit'][None])
        values['post_success_return'] = (data['reward']*learned).sum(0)
        values['autonomous_hits'] = (data['hit']&learned).sum(0)
        values['decoy_action_rate'] = (data['action'][release:]==batch.decoy).float().mean(0)
        if release:
            starter = torch.tensor([ord(e.start.edges[0][0][0])-65 for e in episode_list])
            values['release_correct_probability'] = data['policy'][release].gather(1,starter[:,None])[:,0]
        if release and args.roles:
            targets = torch.tensor([[ord(a)-65 for a in e.start.edges[0][0]] for e in episode_list])
            if persistent_model:
                hs,zs,base = teacher_context(net,batch,prefix,targets.T)
                probs,products = [],[]
                for i,target in enumerate(targets):
                    score = lookup(net,hs[i],zs[i],base[i])
                    if net.plan_kind == persistent.CONTROL:
                        observed = torch.cat((prefix[:,i],target))
                        step_p = [float(score(j,observed[release+j-4:release+j][None]).reshape(4,-1)[a].logsumexp(0).exp())
                                  for j,a in enumerate(target)]
                        products.append(torch.tensor(step_p).prod().item())
                    else:
                        tape = torch.rand(16,len(target),generator=torch.Generator().manual_seed(
                            items[i].get('draw_seed',894701+i)+1109))
                        initial = data['incoming'][release,i]
                        p,_,step_p = conditioned_mc(score,target.tolist(),initial,suffix_table(),tape)
                        products.append(p)
                    probs.append(step_p)
                p, score = torch.tensor(probs),torch.tensor(products)
            elif chunk_model:
                p, score = phase_f_probability(net,prefix,episode_list)
            else:
                actual = torch.cat((prefix,targets.T))
                teacher = collect(net,batch,draws[:len(actual)],prefix=actual,intervention=arm,
                                  donor=donor,intervention_start=release,native=args.env=='E0')
                p = teacher['policy'][release:].transpose(0,1).gather(-1,targets[...,None])[...,0]
                score = p.prod(1)
            values['reproduction'] = score
            for j in range(p.shape[1]):
                values[f'position_{j+1}'] = p[:,j]
        if paired_baseline is not None:
            d = torch.tensor([ord(row['donor_rule'][0])-65 for row in items])
            values['donor_probability'] = data['policy'][release].gather(-1,d[:,None])[:,0]
            values['release_tv'] = .5*(paired_baseline-data['policy'][release]).abs().sum(-1)
    return values


def main():
    p = argparse.ArgumentParser(description='Evaluate an archived checkpoint on the documented bank')
    p.add_argument('--env',choices=('E0','E1'),required=True)
    p.add_argument('--model',default='EQ')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--bank',choices=('fresh256','legacy16','identifiable6','development','phase-d'))
    p.add_argument('--arm',choices=('natural','forced'),default='natural')
    p.add_argument('--split',choices=('seen','unseen','both'),default='both')
    p.add_argument('--intervention',choices=('real','zero','pins_off','success_mask','donor','identity_sham',
                                            'reverse_order','reverse_rewards','position_zero'),default='real')
    p.add_argument('--oracle',choices=('empty','correct','incorrect','no-success-correct'),default='empty')
    p.add_argument('--roles',action='store_true')
    p.add_argument('--no-decoy',action='store_true')
    p.add_argument('--max-cases',type=int)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    args.bank = args.bank or ('fresh256' if args.env=='E0' else 'development')
    if args.model!='Uniform' and args.checkpoint is None:
        p.error('--checkpoint is required for a learned policy')
    if (args.env=='E1') != (args.bank in ('development','phase-d')):
        p.error('the development and phase-d banks are for structural E1')
    if args.intervention in ('donor','identity_sham') and (args.bank!='identifiable6' or args.arm!='forced'):
        p.error('the same-completion donor uses the E0 identifiable6 forced bank')
    if args.oracle!='empty' and (args.bank!='development' or args.no_decoy or
                                  args.arm!='forced' or args.model not in persistent.PRIMARY):
        p.error('oracle incoming plans require forced E1 evaluation with a persistent or refine model')
    if args.roles and (args.arm!='forced' or (args.no_decoy and args.model in chunking.SPECS and args.model!='EQ')):
        p.error('role analysis uses forced evaluation and the documented chunk reward schedule')
    torch.set_num_threads(1)
    net = checkpoint_model(args.model,args.checkpoint,args.seed)
    planned = isinstance(net,chunking.ChunkEQ)
    if args.roles and planned and args.intervention != 'real':
        p.error('sequence probabilities for the planning models use the real memory path')
    supported = ('real','zero') if isinstance(net,persistent.PlanEQ) else (
        ('real','zero','pins_off','success_mask') if planned else
        ('real','zero','pins_off','success_mask','donor','identity_sham','reverse_order','reverse_rewards','position_zero'))
    if args.intervention not in supported:
        p.error('intervention is not defined for this architecture')
    if args.intervention in ('donor','identity_sham','reverse_order','reverse_rewards','position_zero') and (
            net is None or not hasattr(net.actor,'position_signal') or net.pin is None):
        p.error('this diagnostic requires the original relative episodic-memory actor')
    records = []
    for chunk in range(16 if args.bank=='fresh256' else 1):
        episodes,draws,witness,items = evaluation_bank(args.env,args.bank,chunk,no_decoy=args.no_decoy)
        labels = [('unseen' if (e.start.edges[0][0]=='AB' if args.env=='E0' else e.start.orbit=='ABA') else 'seen')
                  for e in episodes]
        ix = [i for i,label in enumerate(labels) if args.split in ('both',label)]
        if args.max_cases is not None:
            ix = ix[:max(0,args.max_cases-len(records))]
        if not ix:
            break
        prefix = witness[:,ix] if args.arm=='forced' else None
        selected = [episodes[i] for i in ix]
        values = evaluate(net,selected,draws[:,ix],prefix,[items[i] for i in ix],args)
        for j,i in enumerate(ix):
            records.append(dict(model=args.model,env=args.env,bank=args.bank,arm=args.arm,split=labels[i],
                         rule=selected[j].start.edges[0][0],orbit=selected[j].start.orbit,
                         decoy=selected[j].decoy,
                         rep=16*chunk+i%16 if args.env=='E0' else i,
                         case_seed=items[i].get('draw_seed',''),
                         **{k:v[j].item() for k,v in values.items()}))
    if not records:
        p.error('empty evaluation selection')
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('w',newline='') as handle:
            writer = csv.DictWriter(handle,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    summary = {}
    for split in set(row['split'] for row in records):
        group = [row for row in records if row['split']==split]
        summary[split] = {'episodes':len(group),
            **{k:sum(row[k] for row in group)/len(group) for k in
               (('net_return','F12','F60') if args.arm=='natural' else ('free_return','free_hits'))},
            'reuse':sum(r['repeats'] for r in group)/max(1,sum(r['opportunities'] for r in group))}
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
