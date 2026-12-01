from itertools import product
import unittest

import torch

from single_agent.env import Batch, Episode, RULES, single, task, train_rules
from single_agent.extensions.exposure import identifiable


class EnvironmentTests(unittest.TestCase):
    def test_strict_automaton_exhaustive(self):
        conditions = [(rule, decoy, state, act) for rule in (*single(2), *single(3))
                      for decoy, state, act in product(range(4), range(rule.length), range(4))]
        batch = Batch([Episode(rule, decoy) for rule,decoy,_,_ in conditions], horizon=1)
        choice = torch.tensor([a for _,_,_,a in conditions])
        progress = torch.tensor([p for _,_,p,_ in conditions])
        observed = zip(*(x.tolist() for x in batch.step(0,progress,choice)))
        for row, (rule,d,p,a) in zip(observed, conditions):
            hit = p==rule.length-1 and chr(65+a)==rule.edges[0][0][p]
            advance = p+1 if not hit and chr(65+a)==rule.edges[0][0][p] else 0
            self.assertEqual(row, (advance, int(hit), 25 if hit else 3 if a==d else -1))

    def test_strict_splits(self):
        self.assertEqual(len(RULES), 12)
        self.assertEqual(len(train_rules('E0')), 11)
        self.assertTrue(all(x.edges[0][0]!='AB' for x in train_rules('E0')))
        self.assertEqual(len(train_rules('E1')), 52)
        self.assertTrue(all(x.orbit!='ABA' for x in train_rules('E1')))

    def test_real_witness_and_no_decoy(self):
        episode = Episode(task('ABA'),1)
        self.assertTrue(identifiable(episode,[0,1,0],decoy_enabled=True))
        self.assertTrue(identifiable(episode,[0,1,0],decoy_enabled=False))
        batch = Batch([episode], decoy_enabled=False)
        _, _, reward = batch.step(0,torch.tensor([0]),torch.tensor([1]))
        self.assertEqual(reward.item(),-1)
