import inspect

from cornac.datasets import movielens
from cornac.eval_methods import StratifiedSplit
from cornac.experiment import Experiment
from cornac.metrics import Recall, NDCG
import cornac.models as models

from .config import MODEL_SAVE_DIR


def get_available_model_names():
    return [
        name
        for name in models.__all__
        if name not in {"Recommender", "NextBasketRecommender", "NextItemRecommender"}
    ]


def _normalize_model_names(model_names):
    if model_names is None:
        return ["MF"]
    if isinstance(model_names, str):
        return [model_names]
    return list(model_names)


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


def _get_evaluation_method(data, seed: int | None = 123):
    return StratifiedSplit(
        data=data,
        group_by="user",
        chrono=False,
        fmt="UIR",
        test_size=0.2,
        val_size=0.0,
        rating_threshold=1.0,
        seed=seed,
        exclude_unknowns=True,
        verbose=False,
    )


class TrainModel:
    def __init__(
        self,
        model_name: str = "MF",
        model_names=None,
        save_dir=MODEL_SAVE_DIR,
    ):
        self._model_names = _normalize_model_names(model_names if model_names is not None else model_name)
        self._save_dir = save_dir

    def run(self):
        data = movielens.load_feedback(fmt="UIR", variant="100K")
        seed = 123
        metrics = [Recall(k=10), NDCG(k=10)]
        trained_models = {}

        for model_name in self._model_names:
            model = _build_model(model_name, seed)
            eval_method = _get_evaluation_method(data, seed)
            Experiment(
                eval_method=eval_method,
                models=[model],
                metrics=metrics,
                user_based=True,
                show_validation=False,
                verbose=False,
                save_dir=f"{self._save_dir}",
            ).run()
            trained_models[model_name] = model

        return trained_models if len(trained_models) > 1 else next(iter(trained_models.values()))


def train_model(model_name: str):
    return TrainModel(model_name=model_name).run()


def train_models(model_names=None):
    return TrainModel(model_names=model_names).run()


if __name__ == "__main__":
    train_model("MF")
