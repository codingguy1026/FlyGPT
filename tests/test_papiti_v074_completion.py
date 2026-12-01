import unittest
from collections import Counter

from papiti_lm import completion_curriculum as c
from papiti_lm.corpus import CharTokenizer
from scripts.train_papiti_foundation import key
from scripts.train_papiti_completion import supported


class CompletionCurriculumTests(unittest.TestCase):
    def test_counts_and_uniqueness(self):
        rows = list(c.train())
        self.assertEqual(len(rows), 798)
        self.assertEqual(len({key(text) for _,_,text in rows}), len(rows))
        counts = Counter(lang for lang,_,_ in rows)
        self.assertEqual(counts, {"en":432,"ko":366})
        self.assertTrue(all(text.endswith(".") for _,_,text in rows))

    def test_diagnostics_disjoint(self):
        train = {key(text) for _,_,text in c.train()}
        dev = list(c.diagnostics())
        keys = [key(s) for p in dev for s in (p.good,p.bad)]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(train.intersection(keys))
        self.assertEqual({p.lang for p in dev},{"en","ko"})

    def test_article_sound_exceptions(self):
        nouns = dict((noun,article) for article,noun in c.ARTICLE_NOUNS)
        self.assertEqual(nouns["university"],"a")
        self.assertEqual(nouns["useful map"],"a")
        self.assertEqual(nouns["European city"],"a")
        self.assertEqual(nouns["unusual plant"],"an")
        self.assertIn("I waited for an hour before the bus came.",c.EN_MISC)

    def test_supported_unknown_and_context(self):
        tok = CharTokenizer(sorted(set("Language: en\nWrite a sentence.Hello.")))
        self.assertTrue(supported(tok,256,"en","Hello."))
        self.assertFalse(supported(tok,256,"en","Hello?"))
        self.assertFalse(supported(tok,5,"en","Hello."))


if __name__ == "__main__":
    unittest.main()
