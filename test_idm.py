import unittest
import numpy as np
import torch

from evaluate import budget, threshold
from model import Decision
from packed import folded, pack, unpack
from prepare import overlaps


class Trials(unittest.TestCase):
    def test_negative_exclusion(self):
        boxes = [(4, 4, 3, 3, 0, 0, 0, 1, 0, 0)]
        self.assertTrue(overlaps(0, 0, 5, boxes))
        self.assertFalse(overlaps(0, 0, 4, boxes))

    def test_threshold_ties(self):
        self.assertEqual(threshold(np.arange(100)), 98)
        self.assertEqual(threshold(np.ones(100)), 1)

    def test_heads(self):
        for head in ["avg", "max", "q1", "q4"]:
            model = Decision(head).eval()
            out = model(torch.randn(2, 1, 64, 64))
            self.assertEqual(tuple(out.shape), (2,))
            self.assertTrue(out.isfinite().all())
        self.assertEqual(budget(Decision("q1")), (6569, 591888))

    def test_folding_and_pack(self):
        torch.manual_seed(3)
        model = Decision("q1").eval()
        x = torch.randn(4, 1, 64, 64)
        expected = model(x)
        model = folded(model)
        torch.testing.assert_close(model(x), expected)
        blob = pack(model, 1.5)
        self.assertEqual(len(blob), 6977)
        restored, t = unpack(blob)
        self.assertEqual(t, 1.5)
        torch.testing.assert_close(restored(x), expected, atol=0.002, rtol=0)
        with self.assertRaises(ValueError):
            unpack(blob[:-1])

    def test_splits(self):
        parts = {}
        for name in ["train", "dev", "test", "scene", "coco"]:
            with np.load(f"data/{name}.npz") as data:
                parts[name] = set(data["ids"])
                if name in ("train", "dev", "test"):
                    np.testing.assert_array_equal(data["labels"][::2], 1)
                    np.testing.assert_array_equal(data["labels"][1::2], 0)
                    np.testing.assert_array_equal(data["ids"][::2], data["ids"][1::2])
        for name in ("train", "dev", "coco"):
            for other, ids in parts.items():
                if name != other:
                    self.assertTrue(parts[name].isdisjoint(ids))


if __name__ == "__main__":
    unittest.main()
