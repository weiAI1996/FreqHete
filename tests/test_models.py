import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from freqhete import PROFILES, FreqHete
from freqhete.encoder import filter_spectrum
from freqhete.profiles import ROOT, weight_path
from freqhete.training import defaults, objective
from freqhete.weights import load_model, save_weights


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.reference = json.loads((ROOT / "results/reference.json").read_text())

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_profiles(self):
        torch.manual_seed(0)
        inputs = torch.randn(2, 1, 3, 65, 81)
        with torch.no_grad():
            for profile in PROFILES:
                with self.subTest(profile=profile):
                    model = FreqHete(profile).eval()
                    result = model(*inputs)
                    self.assertEqual(tuple(result.shape), (1, 2, 65, 81))
                    self.assertTrue(torch.isfinite(result).all())
                    record = self.reference[profile]
                    self.assertEqual(
                        sum(p.numel() for p in model.parameters()), record["parameters"]
                    )
                    self.assertEqual(len(model.state_dict()), record["tensors"])

    def test_incompatible_inputs(self):
        with self.assertRaises(ValueError):
            FreqHete("unrecognized")
        model = FreqHete().eval()
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 65))
        with self.assertRaises(ValueError):
            model(*torch.randn(2, 1, 3, 32, 64))

    def test_complementary_spectral_masks(self):
        x = torch.randn(2, 3, 32, 48)
        low = filter_spectrum(x, PROFILES["freq-low"])
        high = filter_spectrum(x, PROFILES["freq-high"])
        self.assertTrue(torch.allclose(x, low + high, atol=1e-6))
        self.assertTrue(torch.equal(x, filter_spectrum(x, PROFILES["freq-full"])))

    def test_recipes_and_objectives(self):
        self.assertEqual(defaults("htcd")["paste_prob"], 0.5)
        self.assertEqual(defaults("freq-mid")["epochs"], 150)
        self.assertEqual(defaults("xiongan")["epochs"], 400)
        targets = torch.tensor([[[0, 1], [1, 1]]])
        for mode in ("archive", "paper"):
            logits = torch.zeros(1, 2, 2, 2, requires_grad=True)
            value = objective(logits, targets, mode)
            if mode == "archive":
                expected = math.log(2) + 1 - (1 + 1e-5) / (3 + 1e-5)
            else:
                expected = 0.65 * math.log(2) + 1 - (3 + 1e-5) / (5 + 1e-5)
            self.assertAlmostEqual(value.item(), expected * 100, places=4)
            value.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_paper_dice_is_per_sample(self):
        torch.manual_seed(8)
        logits = torch.randn(2, 2, 4, 4)
        masks = torch.stack((torch.zeros(4, 4), torch.ones(4, 4))).long()
        individual = [objective(x[None], y[None], "paper") for x, y in zip(logits, masks)]
        self.assertTrue(
            torch.allclose(objective(logits, masks, "paper"), torch.stack(individual).mean())
        )

    def test_checkpoint_roundtrip_and_rejections(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "saved.safetensors"
            model = FreqHete().eval()
            save_weights(model, dest, epoch=0)
            loaded = load_model("xiongan", dest)
            self.assertFalse(loaded.training)
            loaded_state = loaded.state_dict()
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded_state[key]), key)
            with self.assertRaisesRegex(ValueError, "profile"):
                load_model("htcd", dest)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_model("xiongan", dest, verify=True)
            save_file(
                {"test": torch.ones(1)},
                str(dest),
                metadata={"format": "freqhete-v1", "profile": "xiongan"},
            )
            with self.assertRaises(RuntimeError):
                load_model("xiongan", dest)

    def test_supplied_checkpoints(self):
        available = [p for p in PROFILES if weight_path(p).is_file()]
        if not available:
            self.skipTest("Source-only checkout without weights")
        for profile in available:
            with self.subTest(profile=profile):
                model = load_model(profile)
                self.assertTrue(all(torch.isfinite(x).all() for x in model.state_dict().values()))
                with torch.no_grad():
                    logits = model(*torch.randn(2, 1, 3, 64, 64))
                self.assertTrue(torch.isfinite(logits).all())
