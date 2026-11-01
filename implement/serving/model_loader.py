from pathlib import Path

from cornac.models import Recommender

from .config import MODEL_SAVE_DIR
from .train_model import TrainExampleModel, get_available_model_names


class ModelLoader:
    """Load pre-trained recommendation models."""

    def __init__(self, save_dir: str | Path = MODEL_SAVE_DIR):
        self._save_dir = Path(save_dir)

    def available_model_names(self):
        return get_available_model_names()

    def get_model_path(self, model_name: str) -> str:
        if model_name not in self.available_model_names():
            raise ValueError(
                f"Model không hợp lệ: {model_name}. "
                f"Chọn một trong: {self.available_model_names()}"
            )

        model_dir = self._save_dir / model_name
        model_files = sorted(model_dir.glob("*.pkl"))
        if not model_files:
            print(
                f"\nKhông tìm thấy model đã được huấn luyện cho {model_name}. "
                "Đang huấn luyện một model mẫu..."
            )
            TrainExampleModel(model_name=model_name, save_dir=str(self._save_dir)).run()
            model_files = sorted(model_dir.glob("*.pkl"))

        if not model_files:
            raise FileNotFoundError(
                f"Không tìm thấy file model .pkl trong {model_dir}"
            )
        return str(model_files[-1])

    def load_model(self, model_name: str):
        model_path = self.get_model_path(model_name)
        print(f"Đang nạp {model_name} từ {model_path}")
        return Recommender.load(model_path), model_path
