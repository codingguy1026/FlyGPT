import unittest
from collections import Counter
from scripts import train_papiti_v0793 as exp

class CurriculumTests(unittest.TestCase):
    def test_predicate_and_link_cues(self):
        self.assertEqual(exp.cue("en","The bus arrived."),1)
        self.assertEqual(exp.cue("en","She waited because the bus arrived."),2)
        self.assertEqual(exp.cue("en","The bus near the station."),0)
        self.assertEqual(exp.cue("ko","날씨가 추워서 외투를 입었다."),2)
        self.assertEqual(exp.cue("ko","책상 위에 있는 공책."),0)

    def test_matched_strata_and_determinism(self):
        pool=[{"id":str(i),"text":t} for i,t in enumerate((
            "The driver waited near town.",
            "The painter worked near home.",
            "The runner stopped near school.",
            "The driver near town today.",
            "The painter near home today.",
            "She found an empty box.",
            "He saw an open gate.",
            "She carried an old bag."))]
        a,b=exp.choose_matched(pool,"en",4,42)
        self.assertEqual(len(a),len(b))
        self.assertEqual(Counter(exp.stratum("en",r["text"]) for r in a),
                         Counter(exp.stratum("en",r["text"]) for r in b))
        self.assertTrue(all(exp.cue("en",r["text"])>0 for r in b))
        self.assertEqual((a,b),exp.choose_matched(pool,"en",4,42))

    def test_development_pairs_distinct(self):
        self.assertEqual(len({exp.key(t) for p in exp.DEV for t in (p.good,p.bad)}),
                         2*len(exp.DEV))

    def test_insufficient_pool_fails(self):
        with self.assertRaises(ValueError):
            exp.choose_matched([{"id":"1","text":"The bag on the desk."}],"en",2,42)

if __name__=="__main__":
    unittest.main()
