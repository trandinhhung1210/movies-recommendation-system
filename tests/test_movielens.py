import os
import sys
import unittest
# Thiết lập đường dẫn chuẩn
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from implement.datasets import movielens



class TestMovielens(unittest.TestCase):

    def setUp(self):
        self.ratings_path = os.path.join(ROOT_DIR, "data", "ratings.csv")
        self.movies_path = os.path.join(ROOT_DIR, "data", "movies.csv")

    def test_load_feedback(self):
        if os.path.exists(self.ratings_path):
            feedback = movielens.load_feedback(self.ratings_path)
            self.assertEqual(len(feedback), 100836)
            self.assertEqual(feedback[0],("1","1",4.0))

    def test_load_movies(self):
        if os.path.exists(self.movies_path):
            movies = movielens.load_movies(self.movies_path)
            self.assertEqual(len(movies), 9742)
            self.assertIn("1", movies)
            self.assertEqual(movies['1']['title'],"Toy Story (1995)")
            self.assertIn("Animation", movies["1"]["genres"])

    def test_load_movies_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            movielens.load_movies("HAT.csv")


if __name__ == "__main__":
    unittest.main()