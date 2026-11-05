from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

from ..models import Recommender
from ..experiment import Experiment


class App:
    def __init__(
        self, data, model, eval_method,
        metrics=None,
        *,
        item_metadata=None,
        user_based=True,
        show_validation=False,
        verbose=False,
        input_fn=input,
        output_fn=print,
    ):
        if not callable(input_fn):
            raise TypeError("input_fn phải là một callable.")
        if not callable(output_fn):
            raise TypeError("output_fn phải là một callable.")
        if not isinstance(user_based, bool):
            raise TypeError("user_based phải là bool.")
        if not isinstance(show_validation, bool):
            raise TypeError("show_validation phải là bool.")
        if item_metadata is not None and not isinstance(item_metadata, Mapping):
            raise TypeError("item_metadata phải là mapping hoặc None.")

        self._data = data
        self._model = model
        self._eval_method = eval_method
        self._metrics = [] if metrics is None else list(metrics)
        self._item_metadata = item_metadata
        self._user_based = user_based
        self._show_validation = show_validation
        self._verbose = verbose
        self._input = input_fn
        self._output = output_fn
        self._served_model = None

    def _train_and_load(self, cache_dir):
        if self._model is None or not isinstance(getattr(self._model, "name", None), str):
            raise TypeError("model phải có thuộc tính name dạng chuỗi.")
        if not self._model.name:
            raise ValueError("model.name không được để trống.")
        if self._eval_method is None or not callable(getattr(self._eval_method, "evaluate", None)):
            raise TypeError("eval_method phải cung cấp phương thức evaluate().")

        if self._data is None:
            raise ValueError("data không được là None.")
        try:
            records = list(self._data)
        except TypeError as error:
            raise TypeError("data phải là iterable các bản ghi (user, item, rating).") from error
        if not records:
            raise ValueError("data không được rỗng.")
        if any(not isinstance(record, (tuple, list)) or len(record) != 3 for record in records):
            raise ValueError("Mỗi bản ghi trong data phải có dạng (user, item, rating).")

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
        if not model_files:
            raise FileNotFoundError(
                f"Training không tạo model file trong '{Path(cache_dir) / self._model.name}'."
            )
        return Recommender.load(str(model_files[-1]))

    def _read_recommendation_request(self):
        while True:
            try:
                user_id = self._input("\nNhập user_id, hoặc q để thoát: ").strip()
            except (EOFError, StopIteration):
                return None
            if user_id.lower() == "q":
                return None
            if not user_id:
                self._output("user_id không được để trống.")
                continue

            try:
                k_input = self._input("Nhập số lượng phim muốn gợi ý: ").strip()
            except (EOFError, StopIteration):
                return None
            if k_input.lower() == "q":
                return None
            if not k_input:
                self._output("Số lượng phim không được để trống.")
                continue

            try:
                k = int(k_input)
            except ValueError:
                self._output("Số lượng phim phải là số nguyên dương.")
                continue
            if k > 0:
                return user_id, k
            self._output("Số lượng phim phải là số nguyên dương.")

    def _serve_request(self, user_id, k):
        if self._served_model is None:
            raise RuntimeError("Chưa có model được huấn luyện để phục vụ request.")
        if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
            raise ValueError("k phải là số nguyên dương.")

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
        try:
            with TemporaryDirectory(prefix="recsys-serving-") as cache_dir:
                self._served_model = self._train_and_load(cache_dir)
                while True:
                    request = self._read_recommendation_request()
                    if request is None:
                        break
                    self._serve_request(*request)
        finally:
            self._served_model = None
