from .result import ExperimentResult
from cornac.metrics import METRIC_TYPES
from cornac.models.recommender import Recommender


class Experiment:
    def __init__(
        self, eval_method, models, metrics,
        user_based=True,
        show_validation=True,
        verbose=False,
        save_dir=None,
    ):
        self._eval_method = eval_method
        self._models = models
        self._metrics = metrics
        self._user_based = user_based
        self._show_validation = show_validation
        self._verbose = verbose
        self._save_dir = save_dir
        self._result = None
        self._val_result = None

    def run(self):
        self._result = ExperimentResult()
        if self._show_validation and self._eval_method.val_set is not None:
            self._val_result = ExperimentResult()

        if self._verbose:
            self._eval_method.verbose = self._verbose
            for model in self._models:
                model.verbose = self._verbose

        for model in self._models:
            test_result, val_result = self._eval_method.evaluate(
                model=model,
                metrics=self._metrics,
                user_based=self._user_based,
                show_validation=self._show_validation,
            )

            self._result.append(test_result)
            if self._val_result is not None:
                self._val_result.append(val_result)

            if self._save_dir:
                model.save(self._save_dir)

        output = ""
        if self._val_result is not None:
            output += "\nVALIDATION:\n{}".format(self._val_result)
        output += "\nTEST:\n{}".format(self._result)
        print(output)
