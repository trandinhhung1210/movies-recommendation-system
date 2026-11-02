import os
import sys
import unittest
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from implement.data.reader import Reader
from implement.data.dataset import Dataset

class TestDataset(unittest.TestCase):

    def setUp(self):
        self.data_file = os.path.join(TEST_DIR, "data.txt")
        self.reader = Reader()
        self.data = self.reader.read(self.data_file, fmt="UIR", sep=',')
        self.dataset = Dataset.from_uir(self.data, seed=3010)

    def test_init_and_mapping(self):
        """Kiểm tra số lượng user, item và bảng ánh xạ ID"""
        self.assertEqual(self.dataset.num_users, 3)
        self.assertEqual(self.dataset.num_items, 3)
        self.assertEqual(self.dataset.num_ratings, 5)

        self.assertEqual(self.dataset.user_ids, ["u1", "u2", "u3"])
        self.assertEqual(self.dataset.item_ids, ["i1", "i2", "i3"])

    def test_csr_matrix(self):
        """Kiểm tra ma trận thưa scipy CSR"""
        csr = self.dataset.csr_matrix
        self.assertEqual(csr.shape, (3, 3))

        self.assertEqual(csr[0, 0], 4.0)
        self.assertEqual(csr[0, 1], 3.0)
        self.assertEqual(csr[0, 2], 0.0)

        self.assertIs(self.dataset.csr_matrix, self.dataset.matrix)

    def test_user_data(self):
        """Kiểm tra user_data có trả về đúng phim và rating đã xem chưa"""
        u_data = self.dataset.user_data
        items, ratings = u_data[0]
        self.assertEqual(items, [0, 1])
        self.assertEqual(ratings, [4.0, 3.0])

    def test_idx_iter(self):
        batches = list(self.dataset.idx_iter(idx_range=5, batch_size=2, shuffle=False))
        # 5 phần tử chia batch_size=2 sẽ được 3 batch: [0, 1], [2, 3], [4]
        self.assertEqual(len(batches), 3)
        self.assertTrue(np.array_equal(batches[0], [0, 1]))
        self.assertTrue(np.array_equal(batches[1], [2, 3]))
        self.assertTrue(np.array_equal(batches[2], [4]))

    def test_uir_iter(self):
        """Kiểm tra sinh batch (user, item, rating)"""
        batches = list(self.dataset.uir_iter(batch_size=2, shuffle=False))
        self.assertEqual(len(batches), 3)

        u_batch, i_batch, r_batch = batches[0]
        self.assertEqual(len(u_batch), 2)
        self.assertTrue(np.allclose(r_batch, [4.0, 3.0]))

        # Kiểm tra chế độ binary=True (toàn bộ rating biến thành 1.0)
        bin_batches = list(self.dataset.uir_iter(batch_size=2, shuffle=False, binary=True))
        _, _, bin_r = bin_batches[0]
        self.assertTrue(np.allclose(bin_r, [1.0, 1.0]))

    def test_uij_iter_negative_sampling(self):
        """Kiểm tra sinh batch (user, pos_item, neg_item) cho BPR"""
        batches = list(self.dataset.uij_iter(batch_size=2, shuffle=False))
        self.assertEqual(len(batches), 3)

        for users, pos_items, neg_items in batches:
            for u, pos, neg in zip(users, pos_items, neg_items):
                watched = set(self.dataset.user_data[u][0])

                self.assertIn(pos, watched)

                self.assertNotIn(neg, watched)


if __name__ == "__main__":
    unittest.main()
