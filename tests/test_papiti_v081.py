import random
import tempfile
import unittest
from pathlib import Path

from papiti_lm.corpus import CharTokenizer
from papiti_lm import context_curriculum_v081 as bank
from scripts import train_papiti_v081 as exp

class ContextContrastTests(unittest.TestCase):
    def test_balanced_unique_sampling(self):
        pool=list(bank.candidates("en"))
        a=exp.choose_balanced(pool,500,42)
        b=exp.choose_balanced(pool,500,42)
        self.assertEqual(a,b)
        self.assertEqual(len(a),500)
        self.assertEqual(len({r["family"] for r in a}),40)
        self.assertEqual(len({exp.key(c+" "+t) for r in a
                              for c,t in zip(r["contexts"],r["targets"])}),1000)

    def test_heldout_filter(self):
        row={"lang":"en","contexts":["A.","B."],"targets":["C.","D."]}
        tok=CharTokenizer(list(set("A.B.C.D. "+exp.PROMPTS["en"])))
        self.assertTrue(exp.valid_quad(tok,row,set(),128))
        self.assertFalse(exp.valid_quad(tok,row,{exp.key("A.")},128))
        self.assertFalse(exp.valid_quad(tok,row,{exp.key("A. D.")},128))

    def test_ranking_prefers_matching_context(self):
        import torch
        correct=torch.tensor([[-1.,-3.,-3.,-1.]],requires_grad=True)
        wrong=torch.tensor([[-3.,-1.,-1.,-3.]])
        bias=torch.tensor([[-1.,-3.,-1.,-3.]])
        good=exp.rank_loss_from_scores(correct)
        self.assertLess(float(good.detach()),float(exp.rank_loss_from_scores(bias)))
        self.assertLess(float(exp.rank_loss_from_scores(bias)),float(exp.rank_loss_from_scores(wrong)))
        good.backward()
        self.assertTrue(torch.isfinite(correct.grad).all())
        self.assertLess(float(correct.grad[0,0]),0)
        self.assertGreater(float(correct.grad[0,1]),0)

    def test_epoch_order_reconstructs_remaining_batches(self):
        order=exp.batch_order(101,2)
        self.assertEqual(order[2:],exp.batch_order(101,2)[2:])
        self.assertEqual(sorted(i for b in order for i in b),list(range(101)))
        self.assertNotEqual(order,exp.batch_order(101,3))

    def test_atomic_resume_restores_optimizer_rng_and_cursor(self):
        import torch
        torch.manual_seed(123)
        model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.3),
                                  torch.nn.Linear(4,1))
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        x=torch.tensor([[1.,2.,3.],[3.,1.,2.]])
        def step(m,o):
            o.zero_grad()
            loss=m(x).square().mean()
            loss.backward()
            o.step()
        step(model,opt)
        sig={"version":"test","arm":"context"}
        totals=exp.empty_totals()
        totals["tokens"]=24
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"latest.pt"
            exp.atomic_state(torch,path,exp.state_payload(model,opt,sig,2,25,totals))
            step(model,opt)
            expected={k:v.clone() for k,v in model.state_dict().items()}
            clone=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.3),
                                      torch.nn.Linear(4,1))
            clone_opt=torch.optim.AdamW(clone.parameters(),lr=.001)
            epoch,cursor,saved=exp.restore(path,clone,clone_opt,sig)
            self.assertEqual((epoch,cursor,saved),(2,25,totals))
            step(clone,clone_opt)
            for k,v in clone.state_dict().items():
                self.assertTrue(torch.equal(v,expected[k]),k)
            with self.assertRaisesRegex(ValueError,"signature"):
                exp.restore(path,clone,clone_opt,{"wrong":True})

if __name__=="__main__":
    unittest.main()
