import unittest

from papiti_lm.corpus import CharTokenizer, SubwordTokenizer, EOS, Example
from scripts import train_papiti_v0794 as exp

class PredicateTests(unittest.TestCase):
    def test_natural_spans(self):
        for lang,text,verb in (
            ("en","The dog sleeps on the rug.","sleeps"),
            ("en","She opened the door.","opened"),
            ("ko","아이는 물을 마셨다.","마셨다"),
            ("ko","친구는 학교에 갔다.","갔다"),
        ):
            a,b=exp.natural_span(lang,text)
            self.assertEqual(text[a:b],verb)
        self.assertIsNone(exp.natural_span("en","The dog on the rug."))
        self.assertIsNone(exp.natural_span("ko","책상 위에 공책."))

    def test_focus_exact_and_prompt_excluded(self):
        text="The dog sleeps."
        tok=CharTokenizer(list(set(text+exp.PROMPTS["en"])))
        a,b=text.index("sleeps"),text.index(".")
        x,y,m=exp.focus_mask(tok,text,(a,b),"en",128)
        self.assertEqual(tok.decode([t for t,f in zip(y,m) if f]),"sleeps")
        self.assertFalse(any(m[:len(tok.prompt(exp.PROMPTS["en"]))-1]))
        self.assertEqual(y[-1],EOS)
        self.assertFalse(m[-1])

    def test_bpe_alignment_including_punctuation(self):
        text="She runs."
        tok=SubwordTokenizer.from_examples(
            [Example("x",exp.PROMPTS["en"],text) for _ in range(4)],
            max_merges=32)
        x,y,m=exp.focus_mask(tok,text,(4,8),"en",128)
        self.assertTrue(tok.decode([t for t,f in zip(y,m) if f]).startswith("runs"))
        self.assertFalse(m[-1])

    def test_objective_is_matched_ce_plus_aux(self):
        import torch
        logits=torch.tensor([[[2.,0.,1.],[0.,1.,2.],[1.,0.,2.]]],requires_grad=True)
        labels=torch.tensor([[0,1,-100]])
        focus=torch.tensor([[False,True,False]])
        a,ce,aux=exp.objective(logits,labels,focus,0.)
        b,ce2,aux2=exp.objective(logits,labels,focus,.25)
        self.assertTrue(torch.allclose(a,ce))
        self.assertTrue(torch.allclose(ce,ce2))
        self.assertTrue(torch.allclose(b,a+.25*aux))
        b.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        empty,base,aux=exp.objective(logits,labels,torch.zeros_like(focus),.25)
        self.assertTrue(torch.allclose(empty,base))
        self.assertEqual(float(aux),0.)

if __name__=="__main__":
    unittest.main()
