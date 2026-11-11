#====================================================
# Unit Tests for MF
#    - Invalid Configurations 
#    - Requests before training
#    - Cold-start problem
#    - Algorithm convergence 
#    - Recommendation Pipleline
#====================================================

import os
import sys
import unittest
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TEST_DIR, "../.."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from implement.data.reader import Reader
from implement.data.dataset import Dataset
from implement.models.mf import MF
from implement.models.recommender import ScoreException

class TestMFCases(unittest.TestCase):
    """Bộ kiểm thử đánh giá tính đúng đắn và ổn định của MF"""

    def setUp(self):
        """Khởi tạo tập data từ tests/data/txt trước mỗi test"""
        self.data_file = os.path.join(ROOT_DIR, "tests", "data.txt")
        self.reader = Reader()
        self.data = self.reader.read(self.data_file, fmt = "UIR", sep=",")
        self.dataset = Dataset.from_uir(self.data, seed = 42)

        ratings = self.dataset.uir_tuple[2]
        self.dataset.min_rating = float(np.min(ratings))
        self.dataset.max_rating = float(np.max(ratings))
        self.dataset.global_mean = float(np.mean(ratings))

     # Invalid Configurations 
    def test_case_invalid_configurations(self):
        """Kiểm tra tính hợp lệ của các siêu tham số khi khởi tạo mo hình"""

        # k > 0
        with self.assertRaises(ValueError):
            MF(k = 0)
        with self.assertRaises(ValueError):
            MF(k = -5)
        
        # learning_rate > 0
        with self.assertRaises(ValueError):
            MF(learning_rate=0.0)

        #max_iter >= 1
        with self.assertRaises(ValueError):
            MF(max_iter=0)

        #lambda_reg >= 0
        with self.assertRaises(ValueError):
            MF(lambda_reg=-0.01)

    # Requests before training
    def test_case_requests_before_training(self):
        """Kiểm tra trạng thái huấn luyện mô hình"""
        unfitted_model = MF(k = 5, max_iter=10)

        # Dự đoán điểm trước khi fit
        with self.assertRaises(RuntimeError):
            unfitted_model.score(user_idx=0, item_idx=0)

        with self.assertRaises(RuntimeError):
            unfitted_model.recommend(user_id="u1")

    # Cold-start problem
    def test_case_cold_start(self):
        """Kiểm tra việc phát hiện và xử lí đối tượng chưa train"""
        model = MF(k = 5, max_iter=5, seed = 42)
        model.fit(self.dataset)

        # Item ngoài tập train
        with self.assertRaises(ScoreException):
            model.score(user_idx=0, item_idx=9999)

        # User không tồn tại
        with self.assertRaises(ValueError):
            model.recommend(user_id="unknown_user")

    # Algorithm convergence 
    def test_case_sgd_convergence(self):
        """Đánh giá sự hội tụ của thuật toán SGD"""
        # Train model ở epoch 1
        model_epoch_1 = MF(k = 10, max_iter=1, learning_rate=0.02, seed=42)
        model_epoch_1.fit(self.dataset)
        rmse_1 = model_epoch_1._compute_rmse(self.dataset)

        # Train model sau 20 epochs
        model_epoch_20 = MF(k = 10, max_iter=20, learning_rate=0.02, seed=42)
        model_epoch_20.fit(self.dataset)
        rmse_20 = model_epoch_20._compute_rmse(self.dataset)

        self.assertLess(rmse_20, rmse_1)

    # Recommendation Pipleline
    def test_case_recommendation_pipeline(self):
        """Kiểm tra luồng gợi ý topK và việc loại bỏ các items đã xem"""

        model = MF(k=8, max_iter=15, seed=42)
        model.fit(self.dataset)

        # Gợi ý số lượng phần tư trả về khớp với k
        recommendations = model.recommend(user_id="u1", k=2, remove_seen=False)
        self.assertEqual(len(recommendations), 2)

        # Gợi ý loại trừ items đã xem
        unseen_recommendations = model.recommend(user_id="u1", k=-1, remove_seen=True, train_set=self.dataset)
        self.assertEqual(unseen_recommendations, ["i3"])

if __name__ == "__main__":
    unittest.main()
