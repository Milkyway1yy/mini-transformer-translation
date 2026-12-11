import unittest, json
from pathlib import Path
from nmt.data import group_key, Corpus


class DataTests(unittest.TestCase):
    def test_grouping(self):
        self.assertEqual(group_key("I have 12 cats!"), group_key("i have 5 cats."))

    def test_frozen_splits(self):
        p = Path("data/cmn")
        if not p.exists():
            self.skipTest("prepare the corpus first")
        c = Corpus(p)
        groups = [{r["group"] for r in c.rows(n)} for n in ["train", "val", "test"]]
        self.assertFalse(
            groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]
        )
        self.assertEqual(c.manifest["new_test_exposed_overlap"], 0)
