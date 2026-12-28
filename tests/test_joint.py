import unittest

import numpy as np
import torch

from fpv.evaluation import Predictions, calibrate, evaluate, matched_auc, screening_tables
from fpv.joint import joint_objective


class JointTests(unittest.TestCase):
    def setUp(self):
        self.pred = Predictions(
            score=np.array([[.1, .2, .3], [.1, .4, .4], [.2, .2, 0], [.2, .4, 0]]),
            error=np.array([[0, 0, 0], [0, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=bool),
            valid=np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 1, 0]], dtype=bool),
            prompt=np.array([0, 0, 1, 1]))

    def test_targets_change_with_forecast_and_ignore_padding(self):
        z = torch.tensor([[2., -2., 2., -2.]])
        risk = torch.tensor([[-1., 2., 2., 3.]], requires_grad=True)
        valid = torch.tensor([[True, True, True, False]])
        native = torch.ones_like(z)
        a = joint_objective(z, risk, valid, native)
        a["verify"].backward()
        # After the first error, even a correct action belongs to an erroneous prefix.
        self.assertEqual(risk.grad.sign().tolist(), [[1., -1., -1., 0.]])
        self.assertEqual(a["correct_prefix"].item(), 1.)
        b = joint_objective(z.abs(), risk, valid, native)
        self.assertEqual(b["correct_prefix"].item(), 3.)
        self.assertGreater(b["verify"].item(), a["verify"].item())

    def test_histogram_matches_direct_prefix_selection(self):
        p = self.pred
        thresholds, curve = calibrate(p)
        self.assertEqual(thresholds, {"100": 1.0})
        for row in curve:
            take = p.valid & (p.score <= row["tau"])
            self.assertEqual(row["errors"], (take & p.error).any(1).sum())
            self.assertEqual(row["paths"], take.any(1).sum())
            self.assertEqual(row["actions"], take.sum(1).mean())
        result = evaluate(p, thresholds)
        self.assertEqual(result[0]["status"], "unsupported")
        self.assertEqual(result[-1]["status"], "fail")
        self.assertEqual(result[-1]["errors"], 2)

    def test_screening_and_ties(self):
        tables = screening_tables(self.pred, {"25": .2}, min_group=2)
        first, second = tables["prompts"]
        self.assertEqual((first["errors_accepted"], first["errors_rejected"]), (0, 1))
        self.assertEqual((second["errors_accepted"], second["errors_rejected"]), (1, 0))
        self.assertEqual(tables["length_detail"][1]["gap_pp"], 0.)
        self.assertEqual([r["count"] for r in tables["length_profile"]], [0, 2, 2, 0])
        auc = matched_auc(self.pred, lengths=(1, 2))
        self.assertAlmostEqual(auc[1], 2.5 / 3)
        self.assertEqual(auc[2], .5)


if __name__ == "__main__":
    unittest.main()
