"""Small comparisons against the original source and saved parameters, with no updates."""
import argparse
import csv
import gzip
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from single_agent.env import Batch, model_observation, training_batch
from single_agent.evaluate import checkpoint_model, episode_metrics, evaluation_bank, evaluate
from single_agent.extensions import chunk_rollout, persistent_rollout
from single_agent.ppo import collect, loss, targets


def close(left, right):
    torch.testing.assert_close(left,right,atol=3e-5,rtol=1e-5)


def check_e0(archive):
    from experiments.generalizable_memory.active_information.design import Run
    from experiments.generalizable_memory.active_information.environment import RULES, step
    from experiments.generalizable_memory.active_information.models import initialize
    from experiments.generalizable_memory.active_information.metrics import evaluate_metrics
    from experiments.generalizable_memory.active_information.rollout import collect as source_collect, forced_prefix
    from experiments.generalizable_memory.active_information.training import training_episodes
    from experiments.generalizable_memory.learning import update as source_update

    bank, draws, prefix, _ = evaluation_bank('E0','fresh256')
    cases = [16*i+(i%4) for i in range(12)]
    cases[0] = 0
    rules = torch.arange(12)
    decoys = torch.tensor([bank[i].decoy for i in cases])
    examples = [bank[i] for i in cases]
    batch = Batch(examples)
    for state in (0,1):
        for action in range(4):
            prev = torch.full((12,),state)
            selected = torch.full((12,),action)
            ns, rw, hit, *_ = step(prev.bool(),selected,rules,decoys,rules,'E0',.1)
            actual = batch.step(0,prev,selected)
            for x,y in zip(actual,(ns.long(),hit.long(),(rw*10).round().long())):
                close(x,y)
    for name in ('GRU','EQ-GRU','EQ','EQ-Last','EQ-NoPin','T2-LA'):
        alias = 'T2-LA-EQ' if name=='EQ' else name
        run = Run(alias,'E0','AB',.1,11)
        path = archive/run.path/'8000.pt'
        old = initialize(run).eval()
        old.load_state_dict(torch.load(path,weights_only=True),strict=True)
        new = checkpoint_model(name,path,11)
        ow, od, _, tape = training_episodes(run,7)
        new_tasks, new_draws = training_batch('E0',11,7)
        assert [x.start.edges[0][0] for x in new_tasks] == [RULES[x] for x in ow.tolist()]
        assert [x.decoy for x in new_tasks] == od.tolist()
        close(new_draws,tape)
        for tape in (None, prefix[:,cases]):
            data = source_collect(old,run,rules,decoys,rules,draws[:,cases],prefix=tape)
            ours = collect(new,batch,draws[:,cases],prefix=tape,native=True)
            for k in ('raw','reward','action','hit','old_logp','value','policy'):
                close(ours[k],data[k])
            f = torch.arange(10)
            with torch.no_grad():
                old_logits, old_value, old_meta = old(data['raw'][:9],f)
                new_logits, new_value, new_meta = new(data['raw'][:9],f)
            close(new_logits,old_logits)
            close(new_value,old_value)
            for k in set(new_meta) & set(old_meta):
                if isinstance(new_meta[k],torch.Tensor):
                    close(new_meta[k],old_meta[k])
            release = 0 if tape is None else len(tape)
            frame,_ = evaluate_metrics(old,run,8000,'natural' if not release else 'success_only6',
                                       rules,decoys,data,release)
            for key,value in episode_metrics(ours,release).items():
                close(value,torch.tensor(frame[key].tolist(),dtype=value.dtype))
        new_loss = loss(new,ours,*targets(ours),verify=True).item()
        with patch.object(torch.Tensor,'backward',return_value=None):
            logged = source_update(old,Mock(),data,0,boundary=6,early_weight=.5,gae_lambda=.95)
        assert abs(new_loss-logged[0]['ppo'])<1e-6,(name,new_loss,logged[0]['ppo'])
        print(f'E0 checkpoint, sampler, logits/value, natural/forced tape, metrics and PPO loss: {name}')


def check_donor(original, archive):
    path = archive/'runs/generalizable_memory/active_information/E0/T2-LA-EQ/AB/11/8000.pt'
    net = checkpoint_model('EQ',path,11)
    episodes,draws,prefix,items = evaluation_bank('E0','identifiable6')
    with (original/'final_analysis/DATA/frozen_memory_cases.csv').open(newline='') as f:
        cases = list(csv.DictReader(f))
    for current, stored in [('real','real'),('donor','same_completion_donor'),
                            ('identity_sham','identity_sham'),('zero','zero_context'),
                            ('success_mask','success_memory_removal'),('reverse_rewards','reward_reversal'),
                            ('reverse_order','raw_order_reversal'),('position_zero','position_signal_zero'),
                            ('pins_off','pins_off')]:
        target = [r for r in cases if r['rule']=='AB' and r['rep'] in ('0','1') and
                  r['intervention']==stored and r['protocol']=='forced']
        assert len(target)==2
        args = SimpleNamespace(no_decoy=False,intervention=current,oracle='empty',env='E0',
                               bank='identifiable6',roles=True)
        actual = evaluate(net,episodes[:2],draws[:,:2],prefix[:,:2],items[:2],args)
        for result,reference in [('free_hits','autonomous_hits'),('free_return','post_success_return'),
                                 ('release_correct_probability','release_correct'),('donor_probability','p_donor'),
                                 ('position_2','p_correct_completion'),('release_tv','tv')]:
            tensor = actual[result].float()
            torch.testing.assert_close(tensor,torch.tensor([float(r[reference]) for r in target]),
                                       atol=3e-5,rtol=1e-5,
                                       msg=lambda msg: f'{current} {result}: {msg}')
    print('E0 paired intervention case parity: real, donor, sham and six memory perturbations')


def check_e1(original):
    from experiments.generalizable_memory.structural_generalization.environment import (
        Batch as SourceBatch, Episode as SourceEpisode, task as source_task,
    )
    from scaling.phase_e.evaluate import metrics as source_metrics
    from scaling.phase_e.train import Run as SourceE
    from scaling.phase_f.train import Run as SourceF
    from scaling.phase_f.rollout import collect as source_f_collect
    from scaling.phase_g.train import Run as SourceG
    from scaling.phase_g.rollout import collect as source_g_collect
    from experiments.generalizable_memory.structural_generalization.rollout import collect as source_collect

    bank, eval_draws, witness, items = evaluation_bank('E1','development')
    with (original/'final_analysis/TEMPORAL_ROLE_ANALYSIS.csv').open(newline='') as f:
        recorded = list(csv.DictReader(f))
    for name,run,ours_fn,their_fn in (
            ('EQ',SourceE('E1','EQ'),collect,source_collect),
            ('EQ-CS',SourceE('E1','EQ-CS'),collect,source_collect),
            ('EQ-Joint5-P1',SourceF('E1','EQ-Joint5-P1'),chunk_rollout.collect,source_f_collect),
            ('EQ-Joint5-P1-Persistent',SourceG('E1','EQ-Joint5-P1-Persistent'),
             persistent_rollout.collect,source_g_collect)):
        old = run.load(1600)
        new = checkpoint_model(name,original/run.checkpoint(1600),11)
        source_cases, draws = SourceE('E1','EQ').rollout(4)
        ours_cases, ours_draws = training_batch('E1',11,4)
        assert [(e.start.edges,e.decoy) for e in ours_cases] == [(e.start.edges,e.decoy) for e in source_cases]
        close(ours_draws,draws)
        original_batch = SourceBatch(source_cases[:2])
        new_batch = Batch(ours_cases[:2])
        ours, theirs = ours_fn(new,new_batch,draws[:9,:2]), their_fn(old,original_batch,draws[:9,:2])
        for key in ('raw','reward','action','hit','policy','value','old_logp','plans','incoming'):
            if key in ours and key in theirs:
                close(ours[key],theirs[key])
        print(f'E1 checkpoint, sampler, observation/reward history, likelihood and policy: {name}')
        if name == 'EQ-CS':
            continue
        args = SimpleNamespace(no_decoy=False,intervention='real',oracle='empty',env='E1',
                               bank='development',roles=True)
        roles = evaluate(new,bank[:2],eval_draws[:,:2],witness[:,:2],items[:2],args)
        episodes = [SourceEpisode(source_task(row['rule']),row['decoy']) for row in items[:2]]
        diagnostic = {'diagnostics':True} if their_fn is source_collect else {}
        source_data = their_fn(old,SourceBatch(episodes),eval_draws[:,:2],prefix=witness[:,:2],**diagnostic)
        summary = source_metrics(source_data,episodes,[len(witness)]*2,'forced','E1')
        for actual,key in (('net_return','return_raw'),('free_return','free_return'),('free_hits','free_hits'),
                           ('first_free_hit','first_free'),
                           ('late_hits','late_hits'),('repeats','reuse_hits'),('opportunities','reuse_opportunities')):
            close(roles[actual],torch.tensor([row[key] for row in summary],dtype=roles[actual].dtype))
        for case, row in enumerate(items[:2]):
            expected = [r for r in recorded if r['model']==name and r['bank']=='FG-dev12'
                        and r['checkpoint']=='1600' and r['intervention']=='success_empty'
                        and r['case_seed'] and int(float(r['case_seed']))==row['draw_seed']]
            assert len(expected)==3,(name,row,expected)
            for ref in expected:
                close(roles[f"position_{ref['position']}"][case],
                      torch.tensor(float(ref['correct_probability'])))
                close(roles['reproduction'][case],torch.tensor(float(ref['reproduction'])))
        print(f'E1 archived per-case teacher probabilities and reproduction: {name}')


def check_exposure_archive(original):
    net = checkpoint_model('EQ',original/'runs/phase_d/no_decoy/4000.pt',11)
    episodes,draws,prefix,items = evaluation_bank('E1','phase-d',no_decoy=True)
    with gzip.open(original/'results/phase_d/no_decoy/4000.csv.gz','rt',newline='') as f:
        expected = [row for row in csv.DictReader(f) if row['eval_decoy']=='False' and
                    row['episode'] in ('0','1') and row['arm']=='identifiable_one_success']
    args = SimpleNamespace(no_decoy=True,intervention='real',oracle='empty',env='E1',
                           bank='phase-d',roles=True)
    actual = evaluate(net,episodes[:2],draws[:,:2],prefix[:,:2],items[:2],args)
    assert len(expected)==2
    for ours, stored in [('free_hits','natural_successes'),('free_return','free_return'),
                         ('position_1','position_1'),('position_2','position_2'),
                         ('position_3','position_3'),('reproduction','reproduction')]:
        close(actual[ours].float(),torch.tensor([float(row[stored]) for row in expected]))
    print('E1 Phase D archived no-decoy evaluation, autonomous hits and role probabilities')


if __name__=='__main__':
    import os
    p=argparse.ArgumentParser()
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    args=p.parse_args()
    original,archive=args.original.resolve(),args.archive.resolve()
    sys.path.insert(0,str(original))
    os.chdir(original)
    torch.set_num_threads(1)
    check_e0(archive)
    check_donor(original,archive)
    check_e1(original)
    check_exposure_archive(original)
