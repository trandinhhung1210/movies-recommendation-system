import inspect
import random

from cornac.datasets import movielens
from cornac.eval_methods import StratifiedSplit
from implement.experiment import Experiment
from cornac.metrics import Recall, NDCG
import cornac.models as models

from .config import MODEL_SAVE_DIR


def get_available_model_names():
    return [
        name
        for name in models._MODEL_MODULES
    ]


def _build_model(model_name: str, seed: int | None = 123):
    if model_name not in get_available_model_names():
        raise ValueError(
            f"Model không hợp lệ: {model_name}. Chọn một trong: {get_available_model_names()}"
        )

    model_class = getattr(models, model_name)
    signature = inspect.signature(model_class)
    parameters = {}
    required_parameters = []

    for parameter_name, parameter in signature.parameters.items():
        if parameter_name == "seed":
            parameters[parameter_name] = seed
        elif parameter_name == "name":
            parameters[parameter_name] = model_name
        elif parameter.default is inspect.Parameter.empty:
            required_parameters.append(parameter_name)

    if required_parameters:
        raise ValueError(
            f"Model '{model_name}' cần tham số bắt buộc chưa được cấu hình: "
            f"{', '.join(required_parameters)}"
        )

    return model_class(**parameters)


def _get_evaluation_method(data, seed: int | None, fmt: str):
    return StratifiedSplit(data=data, seed=seed, fmt=fmt)


class TrainExampleModel:
    """Train and evaluate recommendation models."""

    def __init__(
        self,
        model_name: str = "MF",
        save_dir=MODEL_SAVE_DIR,
    ):
        self._model_name = model_name
        self._save_dir = save_dir

    def run(self):
        fmt = "UIR"
        data = movielens.load_feedback(fmt=fmt, variant="100K")

        seed = random.randint(0, 10000)
        print(f"\nModel: {self._model_name}\nSeed: {seed}")

        metrics = [Recall(k=10), NDCG(k=10)]
        model = _build_model(self._model_name, seed)
        eval_method = _get_evaluation_method(data, seed, fmt)
        
        Experiment(
            eval_method=eval_method,
            models=[model],
            metrics=metrics,
            user_based=True,
            show_validation=False,
            verbose=False,
            save_dir=f"{self._save_dir}",
        ).run()
        return model

if __name__ == "__main__":
    TrainModel(model_name="MF").run()
