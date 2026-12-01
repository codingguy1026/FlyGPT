import unittest
from unittest.mock import patch
from papiti_lm.corpus import CharTokenizer, SubwordTokenizer, Example, EOS
from scripts import train_papiti_v080 as exp

class ContextTests(unittest.TestCase):
    def test_context_mask_preserves_target_and_eos(self):
        c,t="The room was dark.","She turned on the lamp."
        for tok in (CharTokenizer(list(set(c+" "+t+exp.PROMPTS["en"]))),
                    SubwordTokenizer.from_examples(
                        [Example("x",exp.PROMPTS["en"],c+" "+t)]*4,max_merges=32)):
            x,y=exp.continuation(tok,"en",c,t,256)
            _,base=exp.continuation(tok,"en","",t,256)
            self.assertEqual([v for v in y if v!=-100],[v for v in base if v!=-100])
            self.assertEqual([v for v in y if v!=-100],tok.encode(t)+[EOS])
            start=len(tok.prompt(exp.PROMPTS["en"]))-1
            self.assertTrue(all(v==-100 for v in y[:start+len(tok.encode(c+" "))]))
            self.assertEqual(len(x),len(y))

    def test_context_bank_distinct_from_dev(self):
        train={exp.key(t) for rows in exp.TRAIN.values() for q in rows for t in q}
        dev={exp.key(t) for rows in exp.DEV.values() for q in rows for t in q}
        self.assertFalse(train & dev)

    def test_paired_probe_cancels_target_bias(self):
        class Model:
            def eval(self):
                pass
        dev=[{"lang":l,"contexts":["C1","C2"],"targets":["T1","T2"]}
             for l in exp.PROMPTS]
        def biased(model,tok,lang,c,t):
            return -1 if t=="T1" else -8
        with patch.object(exp,"score_context",side_effect=biased):
            result=exp.context_probe(Model(),None,dev)
        for r in result.values():
            self.assertEqual(r["mean_paired_margin"],0)
            self.assertEqual(r["paired_wins"],0)
            self.assertEqual(r["choice_wins"],1)
        def relevant(model,tok,lang,c,t):
            return biased(model,tok,lang,c,t)+(2 if c[-1]==t[-1] else 0)
        with patch.object(exp,"score_context",side_effect=relevant):
            result=exp.context_probe(Model(),None,dev)
        for r in result.values():
            self.assertEqual(r["mean_paired_margin"],4)
            self.assertEqual(r["paired_wins"],1)

    def test_eligibility_unknown_and_length(self):
        tok=CharTokenizer(list(set("abc "+exp.PROMPTS["en"])))
        self.assertTrue(exp.eligible(tok,"en","a","b",256))
        self.assertFalse(exp.eligible(tok,"en","a","한",256))
        self.assertFalse(exp.eligible(tok,"en","a","b",1))

if __name__=="__main__":
    unittest.main()
