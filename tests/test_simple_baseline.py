"""Проверки метрик детекции на небольших искусственных примерах."""
import unittest

import torch

from scripts.simple_baseline import DetectionMetrics


class ComparisonChecks(unittest.TestCase):
    def test_perfect_localization_and_classification(self):
        metric = DetectionMetrics(["food"])
        metric.add(torch.tensor([[0, 0, 10, 10, 0.9, 0]], dtype=torch.float32),
                   torch.tensor([[0, 0, 0, 10, 10]], dtype=torch.float32))
        result = metric.compute()
        self.assertGreater(result["mAP50-95"], 0.99)
        self.assertGreater(result["recall"], 0.99)

    def test_classification_without_localization_is_not_a_detection(self):
        metric = DetectionMetrics(["food"])
        metric.add(torch.tensor([[20, 20, 30, 30, 0.9, 0]], dtype=torch.float32),
                   torch.tensor([[0, 0, 0, 10, 10]], dtype=torch.float32))
        self.assertEqual(metric.compute()["mAP50-95"], 0.0)

    def test_wrong_class_is_not_a_true_positive(self):
        metric = DetectionMetrics(["a", "b"])
        metric.add(torch.tensor([[0, 0, 10, 10, 0.9, 1]], dtype=torch.float32),
                   torch.tensor([[0, 0, 0, 10, 10]], dtype=torch.float32))
        self.assertEqual(metric.compute()["mAP50-95"], 0.0)

    def test_missing_detections_keep_targets_in_denominator(self):
        metric = DetectionMetrics(["food"])
        metric.add(torch.empty((0, 6)), torch.tensor([[0, 0, 0, 10, 10]], dtype=torch.float32))
        result = metric.compute()
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["mAP50-95"], 0.0)

    def test_duplicate_predictions_do_not_duplicate_true_positives(self):
        metric = DetectionMetrics(["food"])
        prediction = torch.tensor([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]], dtype=torch.float32)
        metric.add(prediction, torch.tensor([[0, 0, 0, 10, 10]], dtype=torch.float32))
        self.assertEqual(int(metric.metric.stats["tp"][0][:, 0].sum()), 1)

    def test_false_positive_on_empty_image_affects_ap(self):
        metric = DetectionMetrics(["food"])
        metric.add(torch.tensor([[0, 0, 10, 10, 0.9, 0]], dtype=torch.float32),
                   torch.empty((0, 5)))
        metric.add(torch.tensor([[0, 0, 10, 10, 0.8, 0]], dtype=torch.float32),
                   torch.tensor([[0, 0, 0, 10, 10]], dtype=torch.float32))
        self.assertLess(metric.compute()["mAP50-95"], 0.75)


if __name__ == "__main__":
    unittest.main()
