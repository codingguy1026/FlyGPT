import unittest
from collections import Counter

from scripts.train_papiti_v076 import author, select


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"id":str(i),"text":"Sentence %d."%i,
                    "author":"dominant" if i<60 else "author%d"%(i%10)}
                   for i in range(120)]

    def test_matched_counts_and_cap(self):
        a=select(self.rows,40,42,False,.15)
        b=select(self.rows,40,42,True,.15)
        self.assertEqual(len(a),len(b))
        self.assertEqual(len({r["id"] for r in b}),40)
        self.assertLessEqual(max(Counter(map(author,b)).values()),6)
        self.assertEqual(b,select(list(reversed(self.rows)),40,42,True,.15))
        self.assertEqual(a,select(list(reversed(self.rows)),40,42,False,.15))

    def test_infeasible_cap(self):
        with self.assertRaisesRegex(ValueError,"infeasible"):
            select(self.rows[:60],40,42,True,.15)

    def test_missing_author(self):
        self.assertEqual(author({}),author({"author":None}))


if __name__=="__main__":
    unittest.main()
