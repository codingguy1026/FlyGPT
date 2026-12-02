"""Focused unit checks for v082; run with the training environment."""
import unittest

import torch

from papiti_lm import context_curriculum_v082 as bank
from scripts import train_papiti_v082 as v


class GroundingTests(unittest.TestCase):
    def test_masks_ignore_context_and_padding(self):
        # Same targets after two differently sized context prefixes.
        y=torch.tensor([
            [-100,-100,10,11,20,21,4,-100],
            [-100,-100,10,11,30,31,4,-100],
            [-100,10,11,20,21,4,-100,-100],
            [-100,10,11,30,31,4,-100,-100],
        ])
        local,anchor=v.local_masks(y)
        self.assertEqual([int(x) for x in local.sum(-1)],[3,3,3,3])
        self.assertEqual([int(x) for x in anchor.sum(-1)],[5,0,0,5])
        self.assertFalse(bool((local & y.eq(-100)).any()))
        self.assertFalse(bool((anchor & y.eq(-100)).any()))
        self.assertEqual(y[0,local[0]].tolist(),[20,21,4])
        self.assertEqual(y[3,local[3]].tolist(),[30,31,4])

    def test_reject_mismatched_target_tokens(self):
        y=torch.tensor([[10,20,4],[10,30,4],[10,21,4],[10,30,4]])
        with self.assertRaises(ValueError):
            v.local_masks(y)

    def test_preference_and_gradients(self):
        aligned=torch.tensor([[0.,-2.,-2.,0.]],requires_grad=True)
        flipped=torch.tensor([[-2.,0.,0.,-2.]])
        unbiased=torch.zeros(1,4)
        self.assertLess(v.local_rank_from_scores(aligned).item(),
                        v.local_rank_from_scores(unbiased).item())
        self.assertLess(v.local_rank_from_scores(unbiased).item(),
                        v.local_rank_from_scores(flipped).item())
        v.local_rank_from_scores(aligned).backward()
        self.assertTrue(bool(torch.isfinite(aligned.grad).all()))
        self.assertLess(float(aligned.grad[0,0]),0.)
        self.assertGreater(float(aligned.grad[0,1]),0.)
        self.assertGreater(float(aligned.grad[0,2]),0.)
        self.assertLess(float(aligned.grad[0,3]),0.)

    def test_bank_has_two_styles_and_distinct_pairs(self):
        for lang in ("ko","en"):
            rows=list(bank.candidates(lang))
            self.assertEqual({r["style"] for r in rows},{"anaphora","explicit"})
            self.assertEqual(len(rows),len(bank.BANK[lang])*len(bank.SUBJECTS[lang]))
            held={t for q in bank.DEV[lang] for t in q}
            for r in rows:
                self.assertEqual(len(set(r["contexts"]+r["targets"])),4)
                self.assertFalse(set(r["contexts"]+r["targets"]) & held)

    def test_resume_state_preserves_totals(self):
        self.assertEqual(v.empty_totals()["rank_steps"],0)
        self.assertEqual(v.empty_totals()["kl_steps"],0)


if __name__=="__main__":
    unittest.main()
