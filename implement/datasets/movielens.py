import os 
import pandas as pd
from implement.data import Reader

def load_feedback(fpath: str = "data/ratings.csv", reader: Reader = None)-> list:
    "Nạp (user, movie, rating) từ rating.csv"
    if reader is None:
        reader = Reader()

    return reader.read(fpath=fpath, fmt="UIR", sep = ',', skip_line = 1)


def load_movies(fpath: str = "data/movies.csv") -> dict:
    "Nạp metadata phim (Tên, thể loại)"
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Không tìm thấy file metadata phim: '{fpath}'")

    df = pd.read_csv(fpath)
    df["movieId"] = df["movieId"].astype(str)

    return df.set_index("movieId").to_dict(orient= "index")