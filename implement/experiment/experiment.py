import os
from datetime import datetime

from .result import ExperimentResult
from cornac.metrics import METRIC_TYPES
from cornac.models.recommender import Recommender


class Experiment:
    """Run a standard evaluation experiment for a collection of models."""

    def __init__(
        self,
        eval_method,
        models,
        metrics,
        user_based=True,
        show_validation=True,
        verbose=False,
        save_dir=None,
    ):
        self.eval_method = eval_method
        self.models = self._validate_models(models)
        self.metrics = self._validate_metrics(metrics)
        self.user_based = user_based
        self.show_validation = show_validation
        self.verbose = verbose
        self.save_dir = save_dir
        self.result = None
        self.val_result = None

    @staticmethod
    def _validate_models(input_models):
        if not hasattr(input_models, "__len__"):
            raise ValueError("models have to be an array but {}".format(type(input_models)))
        return [model for model in input_models if isinstance(model, Recommender)]

    @staticmethod
    def _validate_metrics(input_metrics):
        if not hasattr(input_metrics, "__len__"):
            raise ValueError("metrics have to be an array but {}".format(type(input_metrics)))
        return [metric for metric in input_metrics if isinstance(metric, METRIC_TYPES)]

    def run(self):
        """Run the standard Cornac experiment."""
        self.result = ExperimentResult()
        if self.show_validation and self.eval_method.val_set is not None:
            self.val_result = ExperimentResult()

        if self.verbose:
            self.eval_method.verbose = self.verbose
            for model in self.models:
                model.verbose = self.verbose

        for model in self.models:
            test_result, val_result = self.eval_method.evaluate(
                model=model,
                metrics=self.metrics,
                user_based=self.user_based,
                show_validation=self.show_validation,
            )

            self.result.append(test_result)
            if self.val_result is not None:
                self.val_result.append(val_result)

            if self.save_dir:
                model.save(self.save_dir)

        output = ""
        if self.val_result is not None:
            output += "\nVALIDATION:\n...\n{}".format(self.val_result)
        output += "\nTEST:\n...\n{}".format(self.result)
        print(output)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        save_dir = "." if self.save_dir is None else self.save_dir
        output_file = os.path.join(save_dir, "CornacExp-{}.log".format(timestamp))
        with open(output_file, "w") as file:
            file.write(output)
