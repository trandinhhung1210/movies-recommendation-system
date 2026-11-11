# =================================================
#
# File định nghĩa
#    1. Hằng số đo lường vector (dùng cho ANN search)
#    2. ANNMixin - bổ sung khả năng tìm vector gần đúng
#    3. Recommender - lớp cơ sở trừu tượng
#
#==================================================

import copy
import os
import pickle
import warnings
from datetime import datetime
from glob import glob
import numpy as np

# =================================================
#Module - level Constants
# =================================================

MEASURE_L2 = "l2 distance aka. Euclidean distance"
MEASURE_DOT = "dot product aka. inner product"
MEASURE_COSINE = "cosine similarity"

# =================================================
#Custom Exception
# =================================================

class ScoreException(Exception):
     """Ngoại lệ được return khi hàm score() gặp user/item chưa từng thấp trong tập huấn luyện"""
     pass

# =================================================
#Module - level Utility Functions
# =================================================

def clip(values, min_val, max_val):
     """Giới hạn giá trị trong đoạn [min_val; max_val]
     
     Hàm này được dùng trong rate() để đảm bảo điểm dự đoán không vượt ra ngoài khoảng điểm hợp lệ
     
     Parameters
     ----------
     values: float hoặc np.ndarray
          Giá trị hoặc mảng cần giới hạn.
     min_val: float
          Chặn dưới
     max_val: float
          Chặn trên
     
     Returns
     -------
     float hoặc np.ndarray
          Giá trị đã được clip
     """
     return np.clip(values, min_val, max_val)

def is_ann_supported(recom):
     """Kiểm tra xem mô hình gợi ý có hỗ trợ tìm kiếm ANN không
     
     Parameters
     ----------
     recom: Recommender
          Mô hình cần kiểm tra
     
     Returns
     -------
     bool
          True nếu mô hình hỗ trợ ANN Search
     """
     return getattr(recom, "_ann_supported", False)

class ANNMixin:
     """Mixin bổ sung khả năng Approximate Nearest Neighbor Search
     
     Mô hình kế thừa Mixin cung cấP vector đặc trưng của user và item, cho phép tìm kiếm item gần đúng nhanh hơn trong không gian vector chiều cao thay vì duyệt toàn bộ list
     """
     _ann_supported = True

     def get_vector_measure(self):
          """Trả về loại độ đo khoảng cách (MEASURE_DOT, MEASURE_COSINE, MEASURE_L2).
          
          Returns
          -------
          np.ndarray, shape (num_users, k):
               Ma trận latent factory của users, mỗi hàng là 1 user vector.
               
          Raises
          ------
          NotImplementedError
               Lớp con chưa triển khai phương thức này.
          """
          raise NotImplementedError(
               f"{self.__class__.__name__} chưa cài đặt get_vector_measure()."
          )

     def get_user_vectors(self):
          """Trả về ma trận vector đặc trưng của users
          
          Returns
          -------
          np.ndarray, shape (num_users, k)
               Ma trận latent factor của users, mỗi hàng là 1 user vector
               
          Raises
          ------
          NotImplementedError
               Lớp con chưa triển khai phương thức này
          """
          raise NotImplementedError(
               f"{self.__class__.__name__} chưa cài đặt get_user_vectors()"
          )
     
     def get_item_vectors(self):
          """Trả về ma trận vector đặc trưng của items.
          
          Returns
          -------
          np.ndarray, shape (num_items, k)
               Ma trận latent factor của items, mỗi hàng là 1 item vector.
               
          Raises
          ------
          NotImplementedError
               Lớp con chưa triển khai phương thức này 
          """
          raise NotImplementedError(
               f"{self.__class__.__name__} chưa cài đặt get_item_vectors()"
          )

class Recommender:
     """Lớp cơ sở cho mô hình
     
     Parameters
     ----------
     name: str
          Tên mô hình
     trainable: bool, optional, default: True
          Nếu False, mô hình không được huấn luyện lại (dùng để load mô hình đã huấn luyện sẵn và dùng để dự đoán).
     verbose: bool, optional, default: False
          Nếu True, in ra thông tin quá trình huấn luyện và dự đoán
     
     Attributes
     ----------
     is_fitted: bool
          True khi fit() được gọi thành công.
     num_users: int
          Số lượng users trong tập train
     num_items: int
          Số lượng items trong tập train
     uid_map: dict
          Ánh xạ từ user_id gốc -> user_idx
     iid_map: dict
          Ánh xạ từ item_id gốc -> item_idx
     min_rating: float
          Điểm đánh giá thấp nhất trong tập train
     max_rating: float
          Điểm đánh giá cao nhất trong tập train
     global_mean: float
          Trung bình của tất cả điểm đánh giá trong tập train
     """

     def __init__(self, name, trainable=True, verbose=False):
          self.name = name
          self.trainable = trainable
          self.verbose = verbose
          self.is_fitted = False 

          self.num_users = None
          self.num_items = None
          self.uid_map = None
          self.iid_map = None
          self.min_rating = None
          self.max_rating = None
          self.global_mean = None

          #List tên thuộc tính sẽ bị bỏ qua khi deepcopy hoặc save
          self.ignored_attrs = ["train_set", "val_set"] 

          self.__user_ids = None
          self.__item_ids = None

     #==================================================
     #Properties
     #==================================================

     @property
     def total_users(self):
          """Tổng users (bao gồm cả user trong tập val/test)"""
          # Nếu uid_map đã được gán -> dùng độ dài của nó
          # Nếu chưa -> gọi về num_users
          return len(self.uid_map) if self.uid_map is not None else self.num_users 

     @property
     def total_items(self):
          """Tổng số item (bao gồm cả item trong tập val/test)"""
          return len(self.iid_map) if self.iid_map is not None else self.num_items

     @property
     def user_ids(self):
          """Danh sách các raw user ID theo thứ tự index"""
          if self.__user_ids is None:
               self.__user_ids = list(self.uid_map.keys())
          return self.__user_ids

     @property
     def item_ids(self): 
          """Danh sách các raw item ID theo thứ tự index"""
          if self.__item_ids is None:
               self.__item_ids = list(self.iid_map.keys())
          return self.__item_ids

     #==================================================
     # Status check method
     #==================================================

     def knows_user(self, user_idx):
          """Kiểm tra xem mô hình có biết user này không (đã thấy trong train).
          
          Parameters
          ----------
          user_idx: int
               Chỉ số của users (sau khi ánh xạ từ ID ban đầu).
          
          Returns
          -------
          bool 
               True nếu user_idx hợp lệ trong khoảng [0; num_users).
          """
          return(
               user_idx is not None and 0 <= user_idx < self.num_users
          )

     def knows_item(self, item_idx):
          """Kiểm tra xem mô hình có biết item này không (đã thấy trong train)
          
          Parameters
          ----------
          item_idx: int
               Chỉ số của item
          
          Returns
          -------
          bool
               True nếu item_idx hợp lệ trong khoảng [0, num_items)
          """
          return(
               item_idx is not None and 0 <= item_idx < self.num_items
          )

     #==================================================
     #Các phương thức cốt lõi và dùng chung
     #==================================================
     def _check_is_fitted(self):
          """Kiểm tra mô hình đã được huấn luyện chưa trước khi dự đoán"""
          if not self.is_fitted:
               raise RuntimeError(
                    f"Mô hình '{self.name}' chưa được train!"
                    " Vui lòng gọi fit(train_set) trước khi dự đoán hoặc gợi ý."
               )
          
     def fit(self, train_set, val_set=None):
          """Khởi tạo thông tin từ tập train và đánh dấu mô hình sẵn sàng
          
          Parameters
          ----------
          train_set: Database
               Tập dữ liệu huấn luyện.
               Các thuộc tính: num_users, num_items, uid_map, iid_map, min_rating, max_rating, global_mean
          val_set: Database, optional
               Tập kiểm định, dùng để đánh giá trong quá trình train
          
          Returns
          -------
          self: Recommender
               Trả về chính object để hỗ trợ method chaining: model.fit(train_set).recommend(user_id)
          """

          if train_set is None or train_set.num_users == 0 or train_set.num_items == 0:
               raise ValueError("train_set không được rỗng.")
          
          # Cảnh báo nếu mô hình ghi đè mô hình cũ
          if self.is_fitted:
               warnings.warn(
                    f"Mô hình '{self.name}' đã được huấn luyện trước đó.",
                    UserWarning,
               )

          #Trích xuất và lưu metadata từ train_set
          self.num_users = train_set.num_users
          self.num_items = train_set.num_items
          self.uid_map = train_set.uid_map
          self.iid_map = train_set.iid_map
          self.min_rating = train_set.min_rating
          self.max_rating = train_set.max_rating
          self.global_mean = train_set.global_mean

          #Lưu tham chiếu đến train_set và val_set
          self.train_set = train_set
          self.val_set = val_set

          self.is_fitted = True

          #Xóa cache danh sách ID
          self.__user_ids = None
          self.__item_ids = None

          return self

     def transform(self, test_set):
          """Tiền xử lí tập test trước khi đánh giá
          
          Parameters
          ----------
          test_set: Database
               Tập data kiểm tra. Có thể chứa user/item chưa thấy trong train
          """
          pass

     def score(self, user_idx, item_idx=None):
          """Dự đoán điểm số giữa user và item/
          
          Parameters
          ----------
          user_idx: int
               Chỉ số của user
          item_idx: int, optional 
               Chỉ số của item
               - Nếu được cung cấp: trả về 1 scalar (điểm cho cặp user-item)
               - Nếu None: trả về np.ndarray điểm của user đó với tất cả items
               
          Returns
          -------
          float hoặc np.ndarray
               Điểm số dự đoán
          
          Raises
          ------
          NotImplementedError
               Lớp con chưa override phương thức này.
          ScoreException
               Khi gặp user/item chưa từng thấy trong tập train.
          """
          raise NotImplementedError(
               f"Mô hình '{self.__class__.__name__}' chưa cài đặt score()."
          )

     def default_score(self):
          """Điểm dự đoán mặc định khi gặp user/item cold-start.
          
          Returns
          -------
          float
               global_mean - trung bình điểm đánh giá toàn hệ thống
          """
          return self.global_mean

     def rate(self, user_idx, item_idx, clipping=True):
          """Dự đoán rating cho cặp (user, item), có clip giá trị
          
          Parameters
          ----------
          user_idx: int
               Chỉ số của user
          item_idx: int
               Chỉ số của item
          clipping: bool, optional, default: True
               Nếu True, clip điểm về đoạn [min_rating, max_rating]
          
          Returns
          -------
          float
               Điểm đánh giá dự đoán đã được clip
          """
          self._check_is_fitted()

          try:
               rating_pred = self.score(user_idx, item_idx)
          except ScoreException:
               #Cold-start: user/item chưa thấy trong train -> dùng giá trị mặc định
               rating_pred = self.default_score()

          if clipping:
               rating_pred = clip(rating_pred, self.min_rating, self.max_rating)

          return rating_pred

     def rank(self, user_idx, item_indices=None, k=-1):
          """Xếp hạng list items cho một user dựa vào điểm dự đoán
          
          Parameters
          ----------
          user_idx: int
               Chỉ số của user
          item_indices: array-like, optional
               Tập con các item cần xếp hạng.
               Nếu None, xếp hạng toàn bộ items.
          k: int, optional, default: -1
               Số lượng item trả về.
               -1 là trả về toàn bộ theo thứ tự.
          
          Returns
          -------
          (ranked_items, item_scores): tuple
               - ranked_items: np.ndarray chỉ số các item đã sắp xếp (cao -> thấp)
               - item_score: np.ndarray điểm tương ứng với item_indices đầu vào
          """
          self._check_is_fitted()

          #Lấy điểm dự đoán cho tất cả items của user này
          try:
               known_item_scores = self.score(user_idx)
          except ScoreException:
               #Cold-start: trả về điểm mặc định cho toàn bộ items
               known_item_scores = np.ones(self.total_items) * self.default_score()

          #Chuẩn bị mảng điểm (gồm cả unknown items nếu có)
          if len(known_item_scores) == self.total_items:
               all_item_scores = known_item_scores
          else:
               all_item_scores = np.ones(self.total_items) * np.min(known_item_scores)
               all_item_scores[: self.num_items] = known_item_scores

          #Xác định list items cần xếp hạng
          if item_indices is None:
               item_indices = np.arange(self.num_items)
          else:
               item_indices = np.asarray(item_indices)

          item_scores = all_item_scores[item_indices]

          #Sắp xếp items theo điểm giảm dần
          if k != -1 and k < len(item_scores):
               partition_idx = np.argpartition(item_scores, -k)
               top_k_idx = partition_idx[-k:]

               sorted_top_k = top_k_idx[np.argsort(item_scores[top_k_idx])[::-1]]
               ranked_items = item_indices[sorted_top_k]

          else:
               ranked_items = item_indices[np.argsort(item_scores)[::-1]]

          return ranked_items, item_scores

     def recommend(self, user_id, k=-1, remove_seen=False, train_set=None):
          """Gợi ý top-K items cho một user dựa trên ID gốc
          
          Parameters
          ----------
          user_id: str hoặc int
               ID gốc của user(như trong dataset gốc)
          k: int, optional, default: -1
               Số lượng items gợi ý
               -1 để gợi ý toàn bộ theo thứ tự
          remove_seen: bool, optional, default: False
               Nếu True, loại bỏ những items user đã gặp trong train
          train_set: Database, optional
               Cần cung cấp nếu remove_seen=True
          
          Returns
          -------
          list
               Danh sách raw item ID được gợi ý, xếp theo relevance giảm dần
          
          Raises
          ------
          ValueError
               Nếu user_id không tồn tại trong mô hình, hoặc k không hợp lệ
          """
          self._check_is_fitted()

          # Kiểm tra tính hợp lệ của k
          if k < -1 or k == 0 or (k != -1 and k > self.total_items):
               raise ValueError(
                    f"k = {k} không hợp lệ. Yêu cầu k = -1 hoặc 1 <= k <= {self.total_items}"
               )
          
          # Ánh xạ user_id -> user_idx
          user_idx = self.uid_map.get(user_id, -1)
          if user_idx == -1:
               raise ValueError(
                    f"User '{user_id}' không tồn tại trong mô hình."
               )

          #Xác định tập candidate items
          item_indices = np.arange(self.total_items)

          if remove_seen:
               if train_set is None:
                    raise ValueError(
                         "Cần cung cấp train_set để loại bỏ các items đã xem."
                    )
               #Tạo mask để lọc items đã gặp
               seen_mask = np.zeros(len(item_indices), dtype=bool)
               if user_idx < train_set.csr_matrix.shape[0]:
                    seen_mask[train_set.csr_matrix.getrow(user_idx).indices] = True
               item_indices = item_indices[~seen_mask]

          #Xếp hạng items và lấy top-K
          ranked_items, _ = self.rank(user_idx, item_indices, k=k)
          if k != -1:
               ranked_items = ranked_items[:k]

          #Ánh xạ ngược item_idx -> raw item_id
          recommendations = [self.item_ids[i] for i in ranked_items]
          return recommendations

     #==================================================
     # Save and load model
     #==================================================

     def save(self, save_dir=None):
          """Lưu mô hình đã train xuống filesystem dưới dạng file .pkl.
          
          Tên file được tạo tự động từ tên mô hình và timestamp hiện tại để tránh ghi đè các phương bản trước
          
          Parameters
          ----------
          save_dir: str, optional
               Đường dẫn thư mục lưu mô hình
               Nếu None, không lưu và trả về None.
               
          Returns
          -------
          str hoặc None
               Đường dẫn đầy đủ đến file .plk đã lưu, hoặc None nếu save_dir=None
          """
          if save_dir is None:
               return None

          #Tạo thư mục con 
          model_dir = os.path.join(save_dir, self.name)
          os.makedirs(model_dir, exist_ok=True)

          #Tạo tên file với timestamp
          timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
          model_file = os.path.join(model_dir, f"{timestamp}.pkl")

          #Tạo bản sao để không serialize con trỏ đến train_set
          saved_model = copy.deepcopy(self)
          with open(model_file, "wb") as f:
               pickle.dump(saved_model, f, protocol=pickle.HIGHEST_PROTOCOL)
          
          if self.verbose:
               print(f"[{self.name}] Mô hình đã được lưu tại: {model_file}")
          
          return model_file

     @staticmethod
     def load(model_path, trainable=False):
          """Tải mô hình đã lưu từ filesystem
          
          Parameters
          ----------
          model_path: str
               Đường dẫn đến file .pkl hoặc thư mục chứa các file .pkl
               Nếu là thư mục, tự động tải file mới nhất
          trainable: bool, optional, default: False
               Nếu True, cho phép huấn luyện tiếp mô hình đã tải
          
          Returns
          -------
          Recommender
               Object mô hình đã được khôi phục đầy đủ trạng thái
          """
          if os.path.isdir(model_path):
               pkl_files = sorted(glob(os.path.join(model_path, "*.pkl")))
               
               if not pkl_files:
                    raise FileNotFoundError(
                         f"Không tìm thấy file .pkl nào trong thư mục: {model_path}"
                    )
               model_file = pkl_files[-1]
          
          else:
               model_file = model_path

          with open(model_file, "rb") as f:
               model = pickle.load(f)

          model.trainable = trainable
          model.load_from = model_file

          return model

     #==================================================
     # Magic method
     #==================================================

     def __deepcopy__(self, memo):
          """Tùy chỉnh deepcopy để bỏ qua các thuộc tính nặng
          
          Parameters
          ----------
          memo: dict
               Dict nội ộ của Python để tránh vòng lặp vô hạn
          """
          cls = self.__class__
          result = cls.__new__(cls)
          memo[id(self)] = result

          ignored = set(self.ignored_attrs)
          for key, value in self.__dict__.items():
               if key in ignored:
                    continue
               setattr(result, key, copy.deepcopy(value, memo))
          
          return result

     def __repr__(self):
          """Biểu diễn chuỗi của object để dễ debug"""
          status = "fitted" if self.is_fitted else "not fitted"
          return (
               f"{self.__class__.__name__}("
               f"name='{self.name}', "
               f"trainable={self.trainable}, "
               f"status={status})"
          )