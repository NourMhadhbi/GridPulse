import unittest

from api.drift_monitoring import (
    build_feature_reference,
    evaluate_feature_drift,
    population_stability_index,
)


class DriftMonitoringTests(unittest.TestCase):
    def test_reference_has_zero_psi_for_same_distribution(self) -> None:
        values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        reference = build_feature_reference(values)

        self.assertAlmostEqual(population_stability_index(reference, values), 0.0)

    def test_psi_detects_shifted_binary_feature(self) -> None:
        reference = build_feature_reference([0.0] * 50 + [1.0] * 50)

        psi = population_stability_index(reference, [1.0] * 100)

        self.assertGreaterEqual(psi, 0.2)

    def test_psi_detects_change_from_constant_baseline(self) -> None:
        reference = build_feature_reference([0.0] * 100)

        psi = population_stability_index(reference, [1.0] * 30)

        self.assertGreaterEqual(psi, 0.2)

    def test_evaluation_reports_features_above_threshold(self) -> None:
        reference = {
            "feature_a": build_feature_reference([0.0, 1.0] * 50),
            "feature_b": build_feature_reference([0.0, 1.0] * 50),
        }
        observations = [
            {"feature_a": 1.0, "feature_b": float(index % 2)}
            for index in range(100)
        ]

        result = evaluate_feature_drift(
            reference,
            observations,
            ["feature_a", "feature_b"],
        )

        self.assertEqual(result["drifted_features"], ["feature_a"])
        self.assertEqual(result["sample_size"], 100)

    def test_reference_rejects_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            build_feature_reference([0.0, float("nan")])


if __name__ == "__main__":
    unittest.main()
