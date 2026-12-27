"""Offline tests: no weights, dataset or GPU required."""

import unittest
from unittest.mock import patch

import torch
from mmss_bench.perturbations import (
    apply_nm,
    add_salt_and_pepper_noise,
    add_gaussian_noise,
)
from mmss_bench.cli import build_arg_parser
from mmss_bench.evaluator import EvalOptions, RobustnessEvaluator
from mmss_bench.reporting import flatten_report_rows, render_markdown_report


class MultiSeedTest(unittest.TestCase):
    def setUp(self):
        self.evaluator = RobustnessEvaluator(None, [], "cpu", ["img"], 1)

    def test_mean_and_sample_sd(self):
        def run_pass(**kwargs):
            score = kwargs["options"].seed
            return dict(
                miou=score,
                mf1=score,
                macc=score,
                per_class=[dict(iou=score, f1=score, acc=score, **{"class": "road"})],
            )

        opts = EvalOptions(modes=["nm"], nm_levels=["low"], nm_seeds=[1, 2, 3])
        with patch.object(self.evaluator, "_run_pass", side_effect=run_pass):
            report = self.evaluator.run(opts)
        low = report["scenarios"]["nm"]["low"]
        self.assertEqual(low["miou"], 2)
        self.assertEqual(low["sample_std"]["miou"], 1)
        self.assertEqual(low["per_class"][0]["iou"], 2)
        self.assertEqual(low["by_seed"]["3"]["miou"], 3)
        self.assertIn("2.000 ± 1.000", render_markdown_report(report))
        self.assertIn("seed=2", [row["entry"] for row in flatten_report_rows(report)])

    def test_reject_duplicate_seeds(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_nm(EvalOptions(nm_seeds=[42, 42]))


class NoiseScopeTest(unittest.TestCase):
    def setUp(self):
        self.images = [
            torch.arange(5 * 3 * 8 * 8).reshape(5, 3, 8, 8).float() + i
            for i in range(4)
        ]
        self.mods = ["img", "depth", "event", "lidar"]

    def test_default_is_sample(self):
        self.assertEqual(build_arg_parser().parse_args([]).noise_scope, "sample")
        self.assertEqual(EvalOptions().noise_scope, "sample")

    def test_same_noise_across_batch_sizes_and_partial_batch(self):
        def sample(size):
            rng = torch.Generator().manual_seed(3407)
            batches = [
                apply_nm(
                    [x[i : i + size] for x in self.images], self.mods, generator=rng
                )
                for i in range(0, 5, size)
            ]
            return [torch.cat(outputs) for outputs in zip(*batches)]

        for a, b in zip(sample(1), sample(4)):
            self.assertTrue(torch.equal(a, b))

    def test_extrema_and_gaussian_exclusion(self):
        x = torch.stack([torch.zeros(3, 8, 8), torch.ones(3, 8, 8)])
        rgb, event = apply_nm([x, x], ["img", "event"], seed=42, density=0.5)
        self.assertTrue(torch.equal(event, x))
        self.assertFalse(torch.equal(rgb, x))

    def test_batch_compatibility(self):
        out = apply_nm(self.images, self.mods, seed=42, noise_scope="batch")
        for i, x in enumerate(self.images):
            seed = 42 + i * 10007
            expected = add_salt_and_pepper_noise(x, seed=seed)
            if i != 2:
                expected = add_gaussian_noise(expected, seed=seed + 5003)
            self.assertTrue(torch.equal(out[i], expected))

    def test_level_selection(self):
        evaluator = RobustnessEvaluator(None, [], "cpu", self.mods, 1)

        def capture(perturb_fn, **kwargs):
            out = perturb_fn(self.images, 0)
            return dict(miou=0, mf1=0, macc=0, per_class=out)

        with patch.object(evaluator, "_run_pass", side_effect=capture):
            single = evaluator.evaluate_nm(EvalOptions(nm_levels=["high"]))
            all_levels = evaluator.evaluate_nm()
        for a, b in zip(single["high"]["per_class"], all_levels["high"]["per_class"]):
            self.assertTrue(torch.equal(a, b))
