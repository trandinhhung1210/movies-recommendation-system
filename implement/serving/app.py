from pathlib import Path
from tempfile import TemporaryDirectory

from cornac.models import Recommender
from ..experiment import Experiment


class App:
    def __init__(
        self, data, model, eval_method,
        metrics=[],
        *,
        item_metadata=None,
        user_based=True,
        show_validation=False,
        verbose=False,
        input_fn=input,
        output_fn=print,
    ):
        self._data = data
        self._model = model
        self._eval_method = eval_method
        self._metrics = metrics
        self._item_metadata = item_metadata
        self._user_based = user_based
        self._show_validation = show_validation
        self._verbose = verbose
        self._input = input_fn
        self._output = output_fn
        self._served_model = None

    def _train_and_load(self, cache_dir):
        Experiment(
            eval_method=self._eval_method,
            models=[self._model],
            metrics=self._metrics,
            user_based=self._user_based,
            show_validation=self._show_validation,
            verbose=self._verbose,
            save_dir=str(cache_dir),
        ).run()

        model_files = sorted((Path(cache_dir) / self._model.name).glob("*.pkl"))
        return Recommender.load(str(model_files[-1]))

    def _read_recommendation_request(self):
        while True:
            user_id = self._input("\nNhập user_id, hoặc q để thoát: ").strip()
            if user_id.lower() == "q":
                return None
            if not user_id:
                self._output("user_id không được để trống.")
                continue

            k_input = self._input("Nhập số lượng phim muốn gợi ý: ").strip()
            if k_input.lower() == "q":
                return None
            if not k_input:
                self._output("Số lượng phim không được để trống.")
                continue

            k = int(k_input)
            if k > 0:
                return user_id, k
            self._output("Số lượng phim phải là số nguyên dương.")

    def _serve_request(self, user_id, k):
        try:
            recommendations = self._served_model.recommend(user_id=user_id, k=k)
        except ValueError as error:
            self._output(f"Không thể tạo gợi ý từ {self._served_model.name}: {error}")
            return

        self._output(f"\nGợi ý từ {self._served_model.name} cho user {user_id}:")
        for index, item_id in enumerate(recommendations, start=1):
            if self._item_metadata is None:
                item_name = item_id
            else:
                try:
                    item_name = self._item_metadata[item_id]["title"]
                except KeyError as error:
                    raise KeyError(
                        f"Không tìm thấy tên item cho item_id '{item_id}'."
                    ) from error
            self._output(f"{index}. {item_name}")

    def run(self):
        with TemporaryDirectory(prefix="recsys-serving-") as cache_dir:
            self._served_model = self._train_and_load(cache_dir)
            while True:
                request = self._read_recommendation_request()
                if request is None:
                    break
                self._serve_request(*request)
        self._served_model = None
