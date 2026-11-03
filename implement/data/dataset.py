from collections import Counter, OrderedDict, defaultdict
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, dok_matrix
from implement.utils.common import validate_format, get_rng


class Dataset:
    def __init__(
        self,
        num_users: int,
        num_items: int,
        uid_map: dict,
        iid_map: dict,
        uir_tuple: tuple,
        timestamps: tuple = None,
        seed: int = None,
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.uid_map = uid_map
        self.iid_map = iid_map
        self.uir_tuple = uir_tuple
        self.seed = seed
        self.rng = get_rng(seed)
        self.num_ratings = len(uir_tuple[0])
        
        ratings = np.asarray(uir_tuple[2], dtype=float)
        self.min_rating = float(ratings.min()) if ratings.size else None
        self.max_rating = float(ratings.max()) if ratings.size else None
        self.global_mean = float(ratings.mean()) if ratings.size else None
    
    @property
    def user_ids(self) -> list:
        """Danh sách các User ID gốc (thứ tự index tương ứng 0, 1, 2...)."""
        return list(self.uid_map.keys())

    @property
    def item_ids(self) -> list:
        """Danh sách các Movie ID gốc."""
        return list(self.iid_map.keys())

    @classmethod
    def from_uir(cls, data: list, seed: int = None):
        """Xây dựng đối tượng Dataset từ danh sách các tuple(uid, iid, rating)"""
        uid_map = {}
        iid_map = {}

        u_list = []
        i_list = []
        r_list = []

        for uid, iid, rating in data:
            if uid not in uid_map:
                uid_map[uid] = len(uid_map)

            if iid not in iid_map:
                iid_map[iid] = len(iid_map)

            u_list.append(uid_map[uid])
            i_list.append(iid_map[iid])
            r_list.append(rating)

        uir_tuple = (
            np.array(u_list, dtype=np.int32),
            np.array(i_list, dtype=np.int32),
            np.array(r_list, dtype=np.float32),
        )

        return cls(
            num_users=len(uid_map),
            num_items=len(iid_map),
            uid_map=uid_map,
            iid_map=iid_map,
            uir_tuple=uir_tuple,
            seed=seed,
        )

    @property
    def csr_matrix(self):
        """Trả về ma trận tương tác thưa dạng Scipy CSR."""
        if not hasattr(self, "_csr_matrix") or self._csr_matrix is None:
            self._csr_matrix = csr_matrix(
                (self.uir_tuple[2], (self.uir_tuple[0], self.uir_tuple[1])),
                shape=(self.num_users, self.num_items),
                dtype=np.float32
            )
        return self._csr_matrix
    
    @property
    def matrix(self):
        """Alias cho csr_matrix để tương thích với Cornac API."""
        return self.csr_matrix

    @property
    def user_data(self) -> dict:
        """Trả về dictionary {user_idx: (list_item_đã_xem, list_ratings)}."""
        if not hasattr(self, "_user_data") or self._user_data is None:
            u_data = defaultdict(lambda: ([], []))

            users = self.uir_tuple[0]
            items = self.uir_tuple[1]
            ratings = self.uir_tuple[2]

            for u, i, r in zip(users, items, ratings):
                u_data[u][0].append(i)
                u_data[u][1].append(r)

            self._user_data = u_data
        return self._user_data

    def idx_iter(self, idx_range: int, batch_size: int = 1, shuffle: bool = False):
        """Cắt và yield từng mảng chỉ số batch."""
        indices = np.arange(idx_range)
        if shuffle:
            self.rng.shuffle(indices)

        for start in range(0, idx_range, batch_size):
            yield indices[start: start + batch_size]

    def uir_iter(self, batch_size: int = 1, shuffle: bool = False, binary: bool = False):
        """Bộ sinh batch (User, Item, Rating) phục vụ mô hình dự đoán rating."""
        for batch_ids in self.idx_iter(self.num_ratings, batch_size, shuffle):
            batch_users = self.uir_tuple[0][batch_ids]
            batch_items = self.uir_tuple[1][batch_ids]

            if binary:
                batch_ratings = np.ones_like(batch_items, dtype=np.float32)
            else:
                batch_ratings = self.uir_tuple[2][batch_ids]

            yield batch_users, batch_items, batch_ratings

    def uij_iter(self, batch_size: int = 1, shuffle: bool = False, binary: bool = False):
        """Bộ sinh batch (User, Pos_item, Neg_item) cho mô hình xếp hạng Top-K (Negative Sampling)."""
        neg_population = np.arange(self.num_items)

        for batch_ids in self.idx_iter(self.num_ratings, batch_size, shuffle):
            batch_users = self.uir_tuple[0][batch_ids]
            batch_pos_items = self.uir_tuple[1][batch_ids]
            batch_neg_items = np.empty_like(batch_pos_items)

            for idx, user in enumerate(batch_users):
                watched = set(self.user_data[user][0])
                if len(watched) >= self.num_items:
                    batch_neg_items[idx] = -1
                    continue
                neg_item = self.rng.choice(neg_population)
                while neg_item in watched:
                    neg_item = self.rng.choice(neg_population)

                batch_neg_items[idx] = neg_item

            yield batch_users, batch_pos_items, batch_neg_items
