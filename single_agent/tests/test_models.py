from itertools import permutations
import unittest
from unittest.mock import patch

import torch

from single_agent.env import Batch, Episode, model_observation, noise, task
from single_agent.evaluate import episode_metrics
from single_agent.models import build
from single_agent.ppo import collect, loss, targets


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_eq_actor_all_permutations(self):
        net = build('EQ').eval()
        actions = torch.tensor([[0],[1],[0],[2],[3],[1]])
        rewards = torch.tensor([[-1],[25],[3],[-1],[-1],[25]])
        marks = torch.arange(len(actions)+1)
        probability = net(model_observation(actions,rewards),marks)[0].softmax(-1)
        for permutation in permutations(range(4)):
            ix = torch.tensor(permutation)
            moved = net(model_observation(ix[actions],rewards),marks)[0].softmax(-1)
            torch.testing.assert_close(moved[...,ix],probability,atol=3e-6,rtol=1e-5)

    @torch.no_grad()
    def test_future_mask_and_replayed_likelihood(self):
        batch = Batch([Episode(task('AB'),1),Episode(task('ACA'),2)])
        for name in ('GRU','EQ-GRU','EQ','EQ-Last','EQ-NoPin','T2-LA'):
            with self.subTest(model=name):
                net = build(name).eval()
                rollout = collect(net,batch,noise(11,25,(9,2)))
                adv, target = targets(rollout)
                self.assertTrue(loss(net,rollout,adv,target,verify=True).isfinite())
                marks = torch.arange(4)
                truncated = net(rollout['raw'][:3],marks)
                full = net(rollout['raw'],marks)
                for short,long in zip(truncated[:2],full[:2]):
                    torch.testing.assert_close(short,long,atol=3e-6,rtol=1e-5)

    def test_ppo_backward_without_an_update(self):
        net = build('EQ')
        batch = Batch([Episode(task('AB'),1),Episode(task('ACA'),2)])
        data = collect(net,batch,noise(11,25,(9,2)))
        objective = loss(net,data,*targets(data),verify=True)
        gradients = torch.autograd.grad(objective,tuple(net.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(any(g.abs().max()>0 for g in gradients))

    @torch.no_grad()
    def test_success_mask_covers_the_full_sequence(self):
        net = build('EQ').eval()
        batch = Batch([Episode(task('AB'),3),Episode(task('ABA'),3)])
        prefix = torch.tensor([[3,0],[0,1],[1,0]])
        with patch.object(net,'step',wraps=net.step) as step:
            data = collect(net,batch,noise(11,25,(4,2)),prefix=prefix,intervention='success_mask')
        self.assertTrue(data['hit'][2].all())
        expected = torch.tensor([[[True,True,False,False]],[[True,False,False,False]]])
        torch.testing.assert_close(step.call_args.kwargs['mask'],expected)

    def test_structural_eval_excludes_given_success_from_late_hits(self):
        hit = torch.zeros(18,1,dtype=torch.bool)
        hit[[11,15]] = True
        data = dict(hit=hit,reward=hit.float()*2.5,state=torch.zeros_like(hit))
        values = episode_metrics(data,12,count_from_release=True)
        for metric in ('late_hits','free_hits','repeats'):
            self.assertEqual(values[metric].item(),1)
        self.assertEqual(values['first_free_hit'].item(),16)
        self.assertNotIn('F12',values)
