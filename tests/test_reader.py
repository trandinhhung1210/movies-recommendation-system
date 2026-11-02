import os
import sys
import unittest

# Đường dẫn thư mục tests và thư mục gốc của dự án
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))

# Thêm ROOT_DIR vào sys.path để luôn import được dù đứng ở bất kỳ đâu
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from implement.data.reader import Reader
from implement.data.exceptions import DataFormatError, EmptyDataError


class TestReader(unittest.TestCase):
    def setUp(self):
        # Dùng os.path.join với TEST_DIR và ROOT_DIR để đường dẫn luôn đúng 100%
        self.data_file = os.path.join(TEST_DIR, "data.txt")
        self.real_data_file = os.path.join(ROOT_DIR, "data", "ratings.csv")
        self.reader = Reader()

    def test_read_data_file(self):
        data = self.reader.read(self.data_file, fmt="UIR", sep=',')
        self.assertEqual(len(data), 5)
        self.assertEqual(data[0], ("u1", "i1", 4.0))

    def test_bin_threshold(self):
        """Chọn 3.5 làm mức phân loại nhị phân"""
        reader = Reader(bin_threshold=3.5)
        data = reader.read(self.data_file, fmt="UIR", sep=',')
        self.assertEqual(data[0], ("u1", "i1", 1.0))
        self.assertEqual(data[1], ("u1", "i2", 0.0))
        self.assertEqual(data[2], ("u2", "i1", 1.0))

    def test_min_frequency_filter(self):
        """Chọn min_user_freq = 1 và min_item_freq = 2"""
        reader = Reader(min_item_freq=2)
        data = reader.read(self.data_file, fmt="UIR", sep=',')
        self.assertEqual(len(data), 4)
        self.assertNotIn(("u3", "i3", 1.0), data)

    def test_validate_format_exception(self):
        with self.assertRaises(ValueError):
            self.reader.read(self.data_file, fmt="PhatVuongDepTrai")

    def test_file_not_found_exception(self):
        with self.assertRaises(FileNotFoundError):
            self.reader.read("kkkk.abc")

    def test_read_real_movielens_data(self):
        if os.path.exists(self.real_data_file):
            feedback = self.reader.read(self.real_data_file, fmt="UIR", sep=',', skip_line=1)
            self.assertEqual(len(feedback), 100836)
            self.assertEqual(feedback[0], ('1', '1', 4.0))


if __name__ == "__main__":
    unittest.main()
