import argparse
import json
from pathlib import Path

import torch

from .env import Batch, orbit_prior, train_rules, training_batch
from .extensions import chunk_rollout, chunking, contextual, persistent, persistent_rollout
from .extensions.exposure import exposure_rollout
from .models import VARIANTS, build
from .ppo import collect, update


def main():
    p = argparse.ArgumentParser(description='Reproduce the strict-split primitive PPO run')
    p.add_argument('--env', choices=['E0', 'E1'], required=True)
    primitive = ('EQ','GRU','GRU-LPQ','T0','T2-LPQ','T2-LA',*VARIANTS)
    p.add_argument('--model', default='EQ', choices=(*primitive,*contextual.VARIANTS,
                   *(name for name in chunking.SPECS if name not in ('EQ','EQ-AR5-P2')),
                   *persistent.PRIMARY,persistent.CONTROL))
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--trials', type=int, default=8000)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--exposure', choices=(0,4,8,16), type=int, default=0,
                   help='Number of the 16 E1 training episodes supplied a success prefix')
    p.add_argument('--no-decoy', action='store_true')
    args = p.parse_args()
    if args.trials < 0 or args.trials % 16:
        p.error('--trials must be a nonnegative multiple of 16')
    diagnostic = args.exposure or args.no_decoy
    if diagnostic and (args.env, args.model) != ('E1','EQ'):
        p.error('success exposure and no-decoy training use E1 EQ')
    torch.set_num_threads(1)
    optimizer_update = update
    rollout = collect
    if args.model in contextual.VARIANTS:
        net = contextual.build(args.model,args.seed)
    elif args.model in (*persistent.PRIMARY,persistent.CONTROL):
        net = persistent.build(args.model,args.seed)
        rollout, optimizer_update = persistent_rollout.collect, persistent_rollout.update
    elif args.model in chunking.SPECS and args.model != 'EQ':
        net = chunking.build(args.model,args.seed)
        rollout, optimizer_update = chunk_rollout.collect, chunk_rollout.update
    else:
        net = build(args.model,args.seed)
    opt = net.optimize()
    config = dict(environment=args.env, model=args.model, seed=args.seed, horizon=60, batch=16,
                  early_weight=.5, early_turns=6, gamma=.99, gae=.95, epochs=3, clip=.1,
                  exposure_per_batch=args.exposure, decoy_enabled=not args.no_decoy)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.out/'config.json'
    if tag.exists() and json.loads(tag.read_text()) != config:
        p.error('output directory belongs to a different run')
    tag.write_text(json.dumps(config, indent=2)+'\n')
    resume = args.out/'resume.pt'
    start = 0
    if diagnostic:
        totals = torch.zeros(len(orbit_prior(train_rules('E1'))),dtype=torch.long)
        injections = totals.clone()
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start = state['trials']
        if diagnostic:
            totals, injections = state['totals'], state['injections']
    if start > args.trials:
        p.error('existing checkpoint is beyond the requested budget')
    if start == 0:
        torch.save(net.state_dict(), args.out/'0.pt')
    for t in range(start, args.trials, 16):
        index = t//16
        episodes, draws = training_batch(args.env, args.seed, index)
        batch = Batch(episodes,decoy_enabled=not args.no_decoy)
        if diagnostic:
            data = exposure_rollout(net,batch,draws,seed=args.seed,index=index,count=args.exposure,
                                    totals=totals,injections=injections)
        elif rollout is collect:
            data = collect(net,batch,draws,native=args.env=='E0' and args.model not in contextual.VARIANTS)
        else:
            data = rollout(net,batch,draws,seed=args.seed*100000+index)
        optimizer_update(net,opt,data)
        mark = t+16
        if mark in (400,800,1600,4000,8000) or mark==args.trials:
            torch.save(net.state_dict(), args.out/f'{mark}.pt')
            temp = resume.with_suffix('.tmp')
            state = dict(trials=mark, model=net.state_dict(), optimizer=opt.state_dict())
            if diagnostic:
                state.update(totals=totals,injections=injections)
            torch.save(state,temp)
            temp.replace(resume)


if __name__=='__main__':
    main()
