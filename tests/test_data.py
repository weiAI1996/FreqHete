import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from freqhete.data import PairedDataset, augment, copy_paste, load_label
from freqhete.engine import evaluate
from freqhete.metrics import confusion_batch, scores
from predict import files
from prepare_data import crop_scenes, overlap_report, scan


def write_image(path, pixels):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(pixels.astype(np.uint8)).save(path)


class Threshold(torch.nn.Module):
    def forward(self, a, b):
        return torch.stack((-a[:, 0], a[:, 0]), dim=1)


class TestPairs(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.mask = np.zeros((8, 8), dtype=np.uint8)
        self.mask[:4, :3] = 1
        self.rgb = np.repeat((self.mask * 255)[:, :, None], 3, axis=2)
        for i in (0, 8, 16):
            name = f"example_a_0_{i}.png"
            for part, pixels in (("A", self.rgb), ("B", self.rgb), ("label", self.mask)):
                write_image(self.root / "test" / part / name, pixels)

    def dataset(self):
        return PairedDataset(self.root, "xiongan", "test")

    def test_metrics_and_partial_batch(self):
        data = self.dataset()
        a, b, label, _ = data[0]
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a[0], 2 * label.float() - 1))
        out = self.root / "out"
        loader = DataLoader(data, batch_size=2)
        report, rows = evaluate(Threshold(), loader, "cpu", mask_dir=out, expected_size=8)
        self.assertEqual(report["pairs"], 3)
        self.assertEqual(report["counts"], dict(tn=156, fp=0, fn=0, tp=36))
        self.assertEqual(report["metrics"]["iou"], 1)
        self.assertEqual(list(rows), data.names)
        np.testing.assert_array_equal(load_label(out / data.names[0]), self.mask)
        with self.assertRaises(FileExistsError):
            evaluate(Threshold(), loader, "cpu", mask_dir=out)
        with self.assertRaises(ValueError):
            evaluate(Threshold(), loader, "cpu", expected_size=16)
        with self.assertRaises(ValueError):
            evaluate(Threshold(), DataLoader(data, batch_size=2, drop_last=True), "cpu")

    def test_labels_and_pair_validation(self):
        name = self.dataset().names[0]
        label = self.root / "test" / "label" / name
        write_image(label, self.mask * 255)
        np.testing.assert_array_equal(load_label(label), self.mask)
        write_image(label, self.mask * 2)
        with self.assertRaises(ValueError):
            self.dataset()[0]
        write_image(label, self.mask[:4])
        with self.assertRaises(ValueError):
            self.dataset()[0]
        write_image(self.root / "test" / "A" / "extra.png", self.rgb)
        with self.assertRaises(ValueError):
            self.dataset()
        with self.assertRaises(ValueError):
            files(self.root / "test/A", self.root / "test/B", self.root / "out")

    def test_shared_geometry(self):
        rgb = Image.fromarray(self.rgb)
        label = Image.fromarray(self.mask)
        with patch("freqhete.data.random.random", side_effect=[1, 1, 0, 0]):
            a, b, m = augment(rgb, rgb, label, 8)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.array(a)[:, :, 1], np.array(m) * 255)
        np.testing.assert_array_equal(m, self.mask[::-1, ::-1])
        blank = Image.new("RGB", rgb.size)
        copied = copy_paste((blank, blank, Image.new("L", rgb.size)), (rgb, rgb, label))
        for result, expected in zip(copied, [rgb, rgb, label]):
            np.testing.assert_array_equal(result, expected)

    def test_crop_and_overlap(self):
        names = ["example_a_0_0.png", "example_a_2_2.png"]
        source = self.root / "scenes"
        for part, pixels in (("A", self.rgb), ("B", self.rgb), ("label", self.mask)):
            write_image(source / part / "example_a.png", pixels)
        target = self.root / "out"
        crop_scenes(source, target, names, 4)
        with self.assertRaises(ValueError):
            crop_scenes(source, target, names, 4)
        with patch("freqhete.data.manifest", side_effect=[[n] for n in names]):
            train = PairedDataset(target, "xiongan", "train")
            test = PairedDataset(target, "xiongan", "test")
        _, train_blocks = scan(train, 4, overlap=True)
        _, test_blocks = scan(test, 4, overlap=True)
        report = overlap_report(train_blocks, test_blocks, test.names, 4)
        self.assertEqual(report["unique_quadrants_also_in_train"], 1)
        self.assertEqual(report["test_tiles_by_number_of_shared_quadrants_0_to_4"], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(test[0][2].numpy(), self.mask[2:6, 2:6])


class TestMetrics(unittest.TestCase):
    def test_confusions(self):
        truth = np.array([[[0, 0, 1], [1, 1, 1]]])
        pred = np.array([[[0, 1, 0], [0, 1, 1]]])
        counts = confusion_batch(truth, pred)[0]
        self.assertEqual(counts.tolist(), [1, 1, 2, 2])
        self.assertEqual(scores(counts), dict(precision=2 / 3, recall=1 / 2, f1=4 / 7, iou=2 / 5))
        self.assertEqual(sum(scores([1, 0, 0, 0]).values()), 0)
        with self.assertRaises(ValueError):
            confusion_batch(truth, 2 * pred)
        with self.assertRaises(ValueError):
            confusion_batch(truth, pred[0])
