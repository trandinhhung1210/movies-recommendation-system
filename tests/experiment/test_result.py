import unittest

from implement.experiment.result import ExperimentResult, Result


class TestResult(unittest.TestCase):
    def test_result_formats_average_metrics(self):
        result = Result(
            model_name="MF",
            metric_avg_results={"MAE": 0.123456, "RMSE": 1.5},
            metric_user_results={"MAE": [0.1, 0.2]},
        )

        self.assertEqual(
            str(result),
            "          MAE       RMSE\n"
            "MF     0.1235     1.5000\n",
        )

    def test_experiment_result_formats_all_models(self):
        results = ExperimentResult(
            [
                Result("MF", {"MAE": 0.123456, "RMSE": 1.5}, {}),
                Result("BPR", {"MAE": 0.987654, "RMSE": 2.25}, {}),
            ]
        )

        self.assertEqual(
            str(results),
            "           MAE       RMSE\n"
            "MF      0.1235     1.5000\n"
            "BPR     0.9877     2.2500\n",
        )

    def test_empty_experiment_result_is_safe_to_format(self):
        self.assertEqual(str(ExperimentResult()), "Không có kết quả.\n")

    def test_result_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            Result("", {"MAE": 0.1}, {})
        with self.assertRaises(ValueError):
            Result("MF", {}, {})
        with self.assertRaises(ValueError):
            Result("MF", {"MAE": float("nan")}, {})

    def test_experiment_result_rejects_non_result_values(self):
        with self.assertRaises(TypeError):
            ExperimentResult([None])

    def test_experiment_result_rejects_inconsistent_metrics(self):
        results = ExperimentResult([Result("MF", {"MAE": 0.1}, {})])
        results.append(Result("BPR", {"RMSE": 0.2}, {}))

        with self.assertRaises(ValueError):
            str(results)


if __name__ == "__main__":
    unittest.main()
