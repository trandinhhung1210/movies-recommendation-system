#====================================================
# Unit Tests for model_layer
#    - Normal case
#    - Unknown users or items
#    - Invalid recommendation parameters
#    - Empty or incomplete data
#    - Invalid configurations
#    - Requests made before model training
#    - Cold-start fallback resilience
#    - Model re-firring overwrite warning
#====================================================

import os
import sys
import unittest
import warnings
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TEST_DIR, "../.."))
if ROOT_DIR not in sys.path:
     sys.path.insert(0, ROOT_DIR)

from implement.data.reader import Reader
from implement.data.dataset import Dataset
from implement.models.recommender import(
     Recommender,
     ANNMixin,
     ScoreException,
)

#====================================================
# Mock classes for testing
#====================================================

class ConcreteRecommender(Recommender):
     """Lớp con thực thi cụ thể của Recommender để kiểm tra luồng hoạt động"""

     def __init__(self, name = "ConcreteRecommender"):
          super().__init__(name = name)

     def score(self, user_idx, item_idx = None):
          if item_idx is not None:
               if not self.knows_item(item_idx):
                    raise ScoreException(f"Item index {item_idx} chưa từng xuất hiện")

               if not self.knows_user(user_idx):
                    raise ScoreException(f"User index {user_idx} chưa từng xuất hiện")

               return float(user_idx * 10 + item_idx)

          else:
               if not self.knows_user(user_idx):
                    raise ScoreException(f"User index {user_idx} chưa từng xuất hiện")
               return np.array([float(user_idx * 10 + i) for i in range(self.num_items)], dtype=np.float64)

class IncompleteANNModel(Recommender, ANNMixin):
     """Mô hình kế thừa ANNMixin nhưng không override methods"""

     def __init__(self, name = "IncompleteANNModel"):
          super().__init__(name = name)

     def score(self, user_idx, item_idx = None):
          return 0.0

class DummyEmptyDataset:
     """Thử đối tượng dataset rỗng để test trường hợp dữ liệu bất thường"""

     def __init__(self, num_users = 0, num_items = 0):
          self.num_users = num_users
          self.num_items = num_items
          self.uid_map = {}
          self.iid_map = {}
          self.min_rating = 0.0
          self.max_rating = 0.0
          self.global_mean = 0.0

#====================================================
# Test suite
#====================================================

class TestRecommenderCases(unittest.TestCase):
     """Kiểm thử robustness và các tình huống lỗi """

     def setUp(self):
          """Thiết lập môi trường kiểm thử với dataset từ tests/data.txt"""
          self.data_file = os.path.join(ROOT_DIR, "tests", "data.txt")
          self.reader = Reader()
          self.data = self.reader.read(self.data_file, fmt = "UIR", sep = ",")
          self.dataset = Dataset.from_uir(self.data, seed = 42)

          ratings = self.dataset.uir_tuple[2]
          self.dataset.min_rating = float(np.min(ratings))
          self.dataset.max_rating = float(np.max(ratings))
          self.dataset.global_mean = float(np.mean(ratings))
          
          self.model = ConcreteRecommender()

     # Normal case
     def test_normal_recommendation(self):
          """Luồng gợi ý hoàn chỉnh trong điều kiện chuẩn"""

          # Train model
          self.model.fit(self.dataset)
          self.assertTrue(self.model.is_fitted)

          # Suggest top-2 for user u1
          recs = self.model.recommend(user_id="u1", k=2, remove_seen=False)
          self.assertEqual(len(recs), 2)
          self.assertEqual(recs, ["i3", "i2"])

          # Exclude products that have been interacted with
          recs_unseen = self.model.recommend(user_id="u1", k=-1, remove_seen=True, train_set=self.dataset)
          self.assertEqual(recs_unseen, ["i3"])

     # Unknown users or items
     def test_case_unknown_users_items(self):
          """Users hoặc items chưa từng xuất hiện"""
          self.model.fit(self.dataset)

          # User không tồn tại 
          with self.assertRaises(ValueError) as ctx:
               self.model.recommend(user_id = "non_existent_user_9999", k = 2)
          self.assertIn("không tồn tại", str(ctx.exception))

          # Item không tồn tại trong tập train khi score
          with self.assertRaises(ScoreException):
               self.model.score(user_idx = 0, item_idx = 9999)

     # Invalid recommendation parameters
     def test_case_invalid_recommendation_parameters(self):
          """Tham số gợi ý không hợp lệ"""
          self.model.fit(self.dataset)

          # k = 0 
          with self.assertRaises(ValueError):
               self.model.recommend(user_id = "u1", k = 0)

          # k < -1
          with self.assertRaises(ValueError):
               self.model.recommend(user_id = "u1", k = -2)

          # k > total_items
          with self.assertRaises(ValueError):
               self.model.recommend(user_id = "u1", k = 999)

          # Yêu cầu loại bỏ item đã xem nhưng không cung cấp train_set
          with self.assertRaises(ValueError) as ctx:
               self.model.recommend(user_id = "u1", remove_seen=True, train_set=None)
          self.assertIn("Cần cung cấp train_set", str(ctx.exception))

     # Empty or incomplete data
     def test_case_empty_incomplete_data(self):
          """Dữ liệu huấn luyện rỗng hoặc không hoàn chỉnh"""
          # Truyền train_set là None
          with self.assertRaises(ValueError) as ctx:
               self.model.fit(None)
          self.assertIn("không được rỗng", str(ctx.exception))

          # Dataset không có user hoặc item
          empty_data = DummyEmptyDataset(num_users=0, num_items=0)
          with self.assertRaises(ValueError) as ctx:
               self.model.fit(empty_data)
          self.assertIn("không được rỗng", str(ctx.exception))

     # Invalid configuration 
     def test_case_invalid_configuration(self):
          """Cấu hình sai hoặc Recommender chưa overide score()"""
          base_model = Recommender(name = "BaseRecommender")
          with self.assertRaises(NotImplementedError):
               base_model.score(0, 0)

          incomlete_model = IncompleteANNModel()
          incomlete_model.fit(self.dataset)

          with self.assertRaises(NotImplementedError):
               incomlete_model.get_vector_measure()

          with self.assertRaises(NotImplementedError):
               incomlete_model.get_user_vectors()

          with self.assertRaises(NotImplementedError):
               incomlete_model.get_item_vectors()

     # Request made before model training
     def test_case_request_before_training(self):
          """Yêu cầu dự đoán trước khi mô hình được train"""
          unfitted_model = ConcreteRecommender()

          # Gọi rate() trước khi train
          with self.assertRaises(RuntimeError) as ctx:
               unfitted_model.rate(user_idx=0, item_idx=0)
          self.assertIn("chưa được train", str(ctx.exception))

          # Gọi rank() trước khi train
          with self.assertRaises(RuntimeError) as ctx:
               unfitted_model.rank(user_idx=0)
          self.assertIn("chưa được train", str(ctx.exception))

          # Gọi recommend() trước khi train
          with self.assertRaises(RuntimeError) as ctx:
               unfitted_model.recommend(user_id="u1")
          self.assertIn("chưa được train", str(ctx.exception))

     # Cold-start fallback resilience
     def test_case_cold_start_fallback(self):
          """Xử lí lỗi khi gặp Cold-start"""
          self.model.fit(self.dataset)

          # rate() với item lạ -> return global_mean(3.0)
          fallback_rate = self.model.rate(user_idx=0, item_idx=9999)
          self.assertEqual(fallback_rate, self.model.default_score())
          self.assertAlmostEqual(fallback_rate, 3.0)

          #rank() với user lạ -> gán điểm mặc định cho toàn bộ
          ranked_items, scores = self.model.rank(user_idx=9999)
          self.assertEqual(len(ranked_items), self.model.total_items)
          np.testing.assert_array_equal(scores, np.ones(self.model.total_items) * self.model.default_score())

     #  Model re-firring overwrite warning
     def test_case_risk_refitting_state(self):
          """Cảnh báo vô tình huấn luyện ghi đè lên model đã có sẵn"""
          self.model.fit(self.dataset)

          with warnings.catch_warnings(record=True) as recorded_warnings:
               warnings.simplefilter("always")
               self.model.fit(self.dataset)
               has_user_warning = any(issubclass(w.category, UserWarning) for w in recorded_warnings)
               self.assertTrue(has_user_warning)

if __name__ == "__main__":
     unittest.main()