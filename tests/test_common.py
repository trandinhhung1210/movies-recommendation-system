import os
import sys
import unittest
import numpy as np

# Thiết lập đường dẫn chuẩn
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from implement.utils import common


class TestUtils(unittest.TestCase):

    def test_validate_format(self):
        """1. Kiểm tra chuẩn hóa định dạng (chấp nhận cả chữ thường)."""
        self.assertEqual(common.validate_format("uir", ["UIR", "UIRT"]), "UIR")
        self.assertEqual(common.validate_format("UIRT", ["uir", "uirt"]), "UIRT")
        # Truyền format lạ phải quăng ValueError
        with self.assertRaises(ValueError):
            common.validate_format("XYZ", ["UIR", "UIRT"])

    def test_estimate_batches(self):
        """2. Kiểm tra tính số lượng batch cần thiết."""
        self.assertEqual(common.estimate_batches(10, 3), 4)
        self.assertEqual(common.estimate_batches(9, 3), 3)
        self.assertEqual(common.estimate_batches(1, 10), 1)
        # batch_size <= 0 phải quăng ValueError
        with self.assertRaises(ValueError):
            common.estimate_batches(10, 0)

    def test_clip(self):
        """3. Kiểm tra hàm ép giá trị rating vào khoảng [min, max]."""
        ratings = np.array([0.5, 3.0, 5.5])
        clipped = common.clip(ratings, 1.0, 5.0)
        self.assertTrue(np.allclose(clipped, [1.0, 3.0, 5.0]))

    def test_sigmoid(self):
        """4. Kiểm tra hàm kích hoạt Sigmoid."""
        self.assertAlmostEqual(common.sigmoid(0.0), 0.5)
        self.assertGreater(common.sigmoid(10.0), 0.99)
        self.assertLess(common.sigmoid(-10.0), 0.01)

    def test_get_rng(self):
        """5. Kiểm tra hàm tạo bộ sinh số ngẫu nhiên."""
        # Truyền None -> Tự tạo generator mặc định
        rng1 = common.get_rng(None)
        self.assertIsNotNone(rng1)

        # Truyền số nguyên seed=42 -> Tạo RandomState
        rng2 = common.get_rng(42)
        self.assertIsInstance(rng2, np.random.RandomState)

        # Truyền vào RandomState có sẵn -> Trả về chính nó
        rng3 = common.get_rng(rng2)
        self.assertIs(rng3, rng2)

        # Truyền kiểu sai (ví dụ string) -> Phải quăng ValueError
        with self.assertRaises(ValueError):
            common.get_rng("seed_sai")

    def test_scale(self):
        """6. Kiểm tra chuẩn hóa min-max scaling về khoảng [target_min, target_max]."""
        arr = [1.0, 2.0, 3.0]
        scaled = common.scale(arr, target_min=0.0, target_max=1.0)
        self.assertTrue(np.allclose(scaled, [0.0, 0.5, 1.0]))

        # Trường hợp mảng toàn số giống nhau
        const_arr = [5.0, 5.0, 5.0]
        scaled_const = common.scale(const_arr, target_min=0.0, target_max=1.0)
        self.assertTrue(np.allclose(scaled_const, [0.0, 0.0, 0.0]))

    def test_safe_indexing(self):
        """7. Kiểm tra cắt mảng an toàn cho cả list và numpy array."""
        # Với Python list
        py_list = ["a", "b", "c", "d"]
        self.assertEqual(common.safe_indexing(py_list, [0, 2]), ["a", "c"])

        # Với NumPy array
        np_arr = np.array([10, 20, 30, 40])
        self.assertTrue(np.array_equal(common.safe_indexing(np_arr, [1, 3]), np.array([20, 40])))

    def test_intersects_and_excepts(self):
        """8. Kiểm tra tìm tập giao và tập hiệu."""
        a = [1, 2, 3, 4]
        b = [3, 4, 5, 6]

        # Giao của a và b là [3, 4]
        inter = common.intersects(a, b)
        self.assertTrue(np.array_equal(inter, [3, 4]))

        # Hiệu: Có trong a nhưng không có trong b là [1, 2]
        exc = common.excepts(a, b)
        self.assertTrue(np.array_equal(exc, [1, 2]))


if __name__ == "__main__":
    unittest.main()