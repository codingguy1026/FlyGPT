import unittest

from scripts.train_papiti_v077 import loop_hits, prefix_of, unlikelihood, bank_digest


class LoopTests(unittest.TestCase):
    def test_normal_repeat_not_loop(self):
        self.assertEqual(list(loop_hits([6,7,6,7,8,9])), [])
        self.assertEqual(list(loop_hits([6]*5)), [])

    def test_adjacent_loops(self):
        self.assertIn((5,(6,7)), list(loop_hits([6,7]*3)))
        self.assertIn((5,(6,)), list(loop_hits([6]*6)))
        self.assertEqual(list(loop_hits([2,7]*3)), [])

    def test_prefix(self):
        self.assertEqual(prefix_of("A little bird flew."),"A little ")
        self.assertEqual(prefix_of("나는 오늘 학교에 갔다."),"나는 오늘 ")

    def test_bank_signature(self):
        self.assertNotEqual(bank_digest([{"bad":6}]),bank_digest([{"bad":7}]))

    def test_loss_gradient(self):
        import torch
        class Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits=torch.nn.Parameter(torch.zeros(10))
            def forward(self,x):
                return self.logits.expand(x.shape[0],x.shape[1],-1)
        m=Dummy()
        batch=[{"context":[1,2,3,6,7],"bad":7},
               {"context":[1,2,3],"bad":7}]
        loss=unlikelihood(m,batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss.detach()),-__import__("math").log(.9),places=6)
        loss.backward()
        self.assertGreater(float(m.logits.grad[7]),0)
        self.assertLess(float(m.logits.grad[8]),0)


if __name__=="__main__":
    unittest.main()
