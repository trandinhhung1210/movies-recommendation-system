from unittest import TestCase
from unittest.mock import patch

from implement.experiment.experiment import Experiment
from implement.experiment.result import Result


class FakeModel:
    def __init__(self, name):
        self.name = name
        self.verbose = False
        self.save_calls = []

    def save(self, save_dir):
        self.save_calls.append(save_dir)


class FakeEvalMethod:
    def __init__(self, val_set):
        self.val_set = val_set
        self.verbose = False
        self.evaluate_calls = []

    def evaluate(self, **kwargs):
        self.evaluate_calls.append(kwargs)
        model = kwargs["model"]
        return (
            Result(model.name, {"MAE": 0.25}, {}),
            Result(model.name, {"MAE": 0.15}, {}),
        )


class TestExperiment(TestCase):
    def test_run_evaluates_models_saves_models_and_prints_results(self):
        eval_method = FakeEvalMethod(val_set=object())
        models = [FakeModel("MF"), FakeModel("BPR")]
        experiment = Experiment(
            eval_method=eval_method,
            models=models,
            metrics=["MAE"],
            user_based=False,
            show_validation=True,
            verbose=True,
            save_dir="/tmp/results",
        )

        with patch("builtins.print") as print_mock:
            experiment.run()

        self.assertEqual(eval_method.verbose, True)
        self.assertEqual([model.verbose for model in models], [True, True])
        self.assertEqual(len(eval_method.evaluate_calls), 2)
        self.assertEqual(
            eval_method.evaluate_calls[0],
            {
                "model": models[0],
                "metrics": ["MAE"],
                "user_based": False,
                "show_validation": True,
            },
        )
        self.assertEqual(
            [model.save_calls for model in models],
            [["/tmp/results"], ["/tmp/results"]],
        )
        self.assertEqual([result.model_name for result in experiment._result], ["MF", "BPR"])
        self.assertEqual(
            [result.model_name for result in experiment._val_result],
            ["MF", "BPR"],
        )
        print_mock.assert_called_once()
        output = print_mock.call_args.args[0]
        self.assertIn("VALIDATION:", output)
        self.assertIn("TEST:", output)
        self.assertIn("0.2500", output)
        self.assertIn("0.1500", output)

    def test_run_accepts_model_generator(self):
        eval_method = FakeEvalMethod(val_set=None)
        models = (FakeModel(name) for name in ("MF", "BPR"))
        experiment = Experiment(eval_method, models, metrics=[])

        with patch("builtins.print"):
            experiment.run()

        self.assertEqual([result.model_name for result in experiment._result], ["MF", "BPR"])

    def test_run_handles_missing_validation_result(self):
        eval_method = FakeEvalMethod(val_set=object())
        eval_method.evaluate = lambda **kwargs: (
            Result("MF", {"MAE": 0.25}, {}),
            None,
        )
        model = FakeModel("MF")
        experiment = Experiment(eval_method, [model], metrics=[], show_validation=True)

        with patch("builtins.print") as print_mock:
            experiment.run()

        self.assertEqual(experiment._val_result, [])
        self.assertNotIn("VALIDATION:", print_mock.call_args.args[0])

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            Experiment(FakeEvalMethod(None), [], metrics=[])
        with self.assertRaises(TypeError):
            Experiment(None, [FakeModel("MF")], metrics=[])
        with self.assertRaises(TypeError):
            Experiment(FakeEvalMethod(None), [FakeModel("MF")], metrics=[], verbose="yes")

    def test_evaluator_must_return_two_results(self):
        eval_method = FakeEvalMethod(None)
        eval_method.evaluate = lambda **kwargs: Result("MF", {"MAE": 0.1}, {})
        experiment = Experiment(eval_method, [FakeModel("MF")], metrics=[])

        with self.assertRaises(TypeError):
            experiment.run()

    def test_run_resets_validation_results(self):
        eval_method = FakeEvalMethod(val_set=object())
        experiment = Experiment(eval_method, [FakeModel("MF")], metrics=[])

        with patch("builtins.print"):
            experiment.run()
        eval_method.val_set = None
        with patch("builtins.print"):
            experiment.run()

        self.assertIsNone(experiment._val_result)

    def test_run_without_validation_does_not_store_validation_results(self):
        eval_method = FakeEvalMethod(val_set=None)
        model = FakeModel("MF")
        experiment = Experiment(
            eval_method=eval_method,
            models=[model],
            metrics=[],
            show_validation=True,
        )

        with patch("builtins.print") as print_mock:
            experiment.run()

        self.assertIsNone(experiment._val_result)
        output = print_mock.call_args.args[0]
        self.assertNotIn("VALIDATION:", output)
        self.assertIn("TEST:", output)


if __name__ == "__main__":
    unittest.main()
