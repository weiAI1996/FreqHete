import json
import unittest

from analyze import ORDER, analyze, read_counts
from evaluate import compare
from freqhete.data import manifest
from freqhete.metrics import scores
from freqhete.profiles import PROFILES, ROOT, weight_path
from freqhete.weights import release_hash


class ReferenceTests(unittest.TestCase):
    def test_splits(self):
        for dataset, ntrain, ntest in (("xiongan", 1901, 413), ("htcd", 3080, 1321)):
            train = manifest(dataset, "train")
            test = manifest(dataset, "test")
            self.assertEqual((len(train), len(test)), (ntrain, ntest))
            self.assertFalse(set(train) & set(test))
            self.assertEqual(test, manifest(dataset, "val"))

    def test_release_manifest(self):
        lines = (ROOT / "weights/SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(PROFILES), len(lines))
        self.assertEqual(
            {line.split()[1] for line in lines}, {weight_path(p).name for p in PROFILES}
        )
        for profile in PROFILES:
            self.assertRegex(release_hash(profile), r"^[0-9a-f]{64}$")

    def test_published_results(self):
        reference = json.loads((ROOT / "results/reference.json").read_text())
        self.assertEqual(set(reference), set(PROFILES))
        for name, config in PROFILES.items():
            with self.subTest(profile=name):
                recorded = reference[name]
                names = manifest(config.dataset, "test")
                rows = read_counts(ROOT / "results" / name / "per_tile.csv", names, config.size)
                totals = rows.sum(axis=0).tolist()
                self.assertEqual(dict(zip(("tn", "fp", "fn", "tp"), totals)), recorded["counts"])
                for env, field in (("torch110", "counts"), ("torch291", "torch291_counts")):
                    counts = recorded[field]
                    self.assertEqual(sum(counts.values()), len(names) * config.size**2)
                    self.assertEqual(counts["tp"] + counts["fn"], totals[2] + totals[3])
                    metrics = scores([counts[k] for k in ("tn", "fp", "fn", "tp")])
                    check = compare(
                        dict(pairs=len(names), counts=counts, metrics=metrics), recorded, env
                    )
                    self.assertTrue(check["same_pairs"] and check["same_counts"])
                    self.assertTrue(check["matches_release_percent"])
                    known = {}
                    if name == "interaction-only":
                        known["f1"] = 0.01
                    if name == "htcd" and env == "torch291":
                        known["iou"] = -0.01
                    self.assertEqual(check["paper_differences_pp"], known)

    def test_analysis(self):
        self.assertEqual(set(ORDER), {k for k, cfg in PROFILES.items() if cfg.controlled})
        expected = json.loads((ROOT / "results/analysis.json").read_text())
        self.assertEqual(analyze(ROOT / "results"), expected)
