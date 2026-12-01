import json
import tempfile
import unittest
from pathlib import Path

from papiti_lm.corpus import DigitSubwordTokenizer
from scripts.train_papiti_foundation import digest
from scripts.train_papiti_v075 import CachedTokenizer, dataset


class ExpandedTests(unittest.TestCase):
    def test_cached_encoding_matches_original(self):
        tokens=list(set("abc 12.한글"))+["ab","abc","한글"]
        merges=[("a","b"),("ab","c"),("한","글")]
        a=DigitSubwordTokenizer(tokens,merges)
        b=CachedTokenizer(tokens,merges)
        for text in ("abc abc.","한글 abc 12","unknown","abcabc",""):
            self.assertEqual(a.encode(text),b.encode(text))
            self.assertEqual(a.encode(text),b.encode(text))

    def test_overlap_and_hash_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m={"version":"v0.7.5-expanded","splits":{}}
            def put(name,s):
                path=root/(name+".jsonl")
                path.write_text(json.dumps({"text":s,"lang":"en"})+"\n",encoding="utf-8")
                m["splits"][name]={"sha256":digest(path),"count":1}
            def manifest():
                (root/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
            put("train","A train.")
            put("valid","A plane.")
            put("old_valid","A boat.")
            manifest()
            self.assertEqual(len(dataset(root)[1]["train"]),1)
            put("valid","a TRAIN.")
            manifest()
            with self.assertRaisesRegex(ValueError,"overlap"):
                dataset(root)
            (root/"valid.jsonl").write_text("changed",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"data changed"):
                dataset(root)


if __name__=="__main__":
    unittest.main()
