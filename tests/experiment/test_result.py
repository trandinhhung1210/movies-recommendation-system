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


if __name__ == "__main__":
    unittest.main()
