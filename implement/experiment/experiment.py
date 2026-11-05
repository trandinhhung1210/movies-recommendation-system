from .result import ExperimentResult


class Experiment:
    def __init__(
        self, eval_method, models, metrics,
        user_based=True,
        show_validation=True,
        verbose=False,
        save_dir=None,
    ):
        if eval_method is None or not callable(getattr(eval_method, "evaluate", None)):
            raise TypeError("eval_method phải cung cấp phương thức evaluate().")
        if isinstance(models, (str, bytes)) or models is None:
            raise TypeError("models phải là iterable các model.")
        self._models = list(models)
        if not self._models:
            raise ValueError("models không được rỗng.")
        if any(model is None or not callable(getattr(model, "save", None)) for model in self._models):
            raise TypeError("Mỗi model phải cung cấp phương thức save().")
        if metrics is None:
            raise ValueError("metrics không được là None.")
        try:
            self._metrics = list(metrics)
        except TypeError as error:
            raise TypeError("metrics phải là iterable.") from error
        if not isinstance(user_based, bool) or not isinstance(show_validation, bool):
            raise TypeError("user_based và show_validation phải là bool.")
        if not isinstance(verbose, bool):
            raise TypeError("verbose phải là bool.")

        self._eval_method = eval_method
        self._user_based = user_based
        self._show_validation = show_validation
        self._verbose = verbose
        self._save_dir = save_dir
        self._result = None
        self._val_result = None

    def run(self):
        self._result = ExperimentResult()
        self._val_result = None
        if self._show_validation and getattr(self._eval_method, "val_set", None) is not None:
            self._val_result = ExperimentResult()

        if self._verbose:
            self._eval_method.verbose = self._verbose
            for model in self._models:
                model.verbose = self._verbose

        for model in self._models:
            evaluation = self._eval_method.evaluate(
                model=model,
                metrics=self._metrics,
                user_based=self._user_based,
                show_validation=self._show_validation,
            )
            if not isinstance(evaluation, tuple) or len(evaluation) != 2:
                raise TypeError("evaluate() phải trả về (test_result, val_result).")
            test_result, val_result = evaluation
            if test_result is None:
                raise ValueError("evaluate() phải trả về test_result.")

            self._result.append(test_result)
            if self._val_result is not None and val_result is not None:
                self._val_result.append(val_result)

            if self._save_dir:
                model.save(self._save_dir)

        output = ""
        if self._val_result is not None and self._val_result:
            output += "\nVALIDATION:\n{}".format(self._val_result)
        output += "\nTEST:\n{}".format(self._result)
        print(output)
