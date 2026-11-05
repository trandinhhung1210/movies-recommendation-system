#====================================================
#
# Triển khai mô hình Matrix Factorization (MF)
# Thuật toán: Stochastic Gradient Descent với Bias
#
# Tham khảo:
#    Koren, Y., Bell, R., & Volinsky, C.
#    "Matrix Factorization Techniques for Recommender Systems."
#    Computer, 42(8), 30–37. 2009.
#
# Công thức dự đoán:
#    r̂_ui = μ + b_u + b_i + p_u^T · q_i
#
# Quy tắc cập nhật SGD
#    e_ui = r_ui − r̂_ui
#    b_u  ← b_u + γ · (e_ui − λ · b_u)
#    b_i  ← b_i + γ · (e_ui − λ · b_i)
#    p_u  ← p_u + γ · (e_ui · q_i − λ · p_u)
#    q_i  ← q_i + γ · (e_ui · p_u − λ · q_i)
#
#====================================================

import numpy as np

from ..recommender import Recommender, ANNMixin, MEASURE_DOT
from ..recommender import ScoreException

DTYPE = np.float32

class MF(Recommender, ANNMixin):
     """Matrix Factorization - Phân rã ma trận đánh giá thành latent factors/
     
     Model học hai ma trận:
          - P ∈ R^(|U| × k) : Ma trận latent factor của users (u_factors)
          - Q ∈ R^(|I| × k) : Ma trận latent factor của items (i_factors)
          
     Và ba vector bias:
          - μ : Trung bình đánh giá toàn hệ thống (global_mean)
          - b_u ∈ R^|U| : Độ lệch đánh giá của từng user (u_biases)
          - b_i ∈ R^|I| : Độ lệch đánh giá của từng item (i_biases)
     
     Điểm dự đoán: r̂_ui = μ + b_u + b_i + p_u^T · q_i

     Parameters
     ----------
     name: str, optional, default: "MF"
          Tên mô hình
     k: int, optional, default: 10
          Số chiều không gian ẩn.
          Giá trị càng lớn cho phép mô hình biểu diễn càng phức tạo nhưng dễ overfitting hơn
     max_iter: int, optional, default: 20
          Số epoch tối đa trong quá trình train SGD
     learning_rate: float, optional, default: 0.01
          Tốc độ học γ (gamma) của thuật toán SGD.
          Giá trị càng lớn thì học càng nhanh nhưng có nguy cơ không hội tụ.
     lambda_reg: float, optional, default: 0.02
          Hệ số điều chuẩn L2 (λ - lambda)
          Phạt các trọng số quá lớn để tránh overfitting
     use_bias: bool, optional, default: True
          Nếu True, sử dụng bias global mean, u_biases, i_biases
          Nếu False, chỉ dùng tích vô hướng: r̂ = p_u^T · q_i.
     early_stop: bool, optional, default: False
          Nếu True, dừng huấn luyện sớm khi RMSE trên val_set không cải thiện
     trainable: bool, optional, default: True
          Nếu False, không huấn luyện lại (dùng khi load mô hình đã train)
     verbose: bool, optional, default: False
          Nếu True, in RMSE sau mỗi epoch
     init_params: dict, optional, default: None
          Khởi tạo tham số từ bên ngoài: 
          {'U': u_factors, 'V': i_factors, 'Bu': u_biases, 'Bi': i_biases}.
          Bỏ trống để tự khởi tạo ngẫu nhiên
     seed: int, optional, default: None
          Seed cho bộ sinh số ngẫu nhiên. Đặt seed để tái lập kết quả

     Attributes:
     -----------
     u_factors: np.ndarray, shape (num_users, k)
          Ma trận latent factor của users (P).
     i_factors: np.ndarray, shape (num_items, k)
          Ma trận latent factor của items (Q)
     u_biases: np.ndarray, shape (num_users, )
          Vector bias của users (b_u)
     i_biases: np.ndarray, shape (num_items, )
          Vector bias của items (b_i).

     """

     def __init__(
          self,
          name = "MF",
          k = 10,
          max_iter = 20, 
          learning_rate = 0.01,
          lambda_reg = 0.02,
          use_bias = True,
          early_stop = False,
          trainable = True,
          verbose = False,
          init_params = None,
          seed = None,
     ):
          super().__init__(name=name, trainable=trainable, verbose=verbose)
          
          # Kiểm tra tính hợp lệ của hyperparameter
          if k <= 0:
               raise ValueError(f"k = {k} không hợp lệ. Yêu cầu k > 0")
          if max_iter <= 0:
               raise ValueError(f"max_iter = {max_iter} không hợp lệ. Yêu cầu max_iter >= 1")
          if learning_rate <= 0.0:
               raise ValueError(f"learning_rate = {learning_rate} không hợp lệ. Yêu cầu learning_rate > 0")
          if lambda_reg < 0.0:
               raise ValueError(f"lambda_reg = {lambda_reg} không hợp lệ. Yêu cầu lambda_reg >= 0")
          
          #Hyperparameters
          self.k = k               
          self.max_iter = max_iter
          self.learning_rate = learning_rate
          self.lambda_reg = lambda_reg
          self.use_bias = use_bias
          self.early_stop = early_stop
          self.seed = seed

          #Model parameters - khởi tạo sau khi fit
          # Cho phép tuyền vào tham số có sẵn qua init_params
          # Nếu không truyền, các ma trận sẽ khởi tạo ngẫu nhiên trong _init() sau khi biết num_users và num_items
          self.init_params = {} if init_params is None else init_params
          self.u_factors = self.init_params.get("U", None)
          self.i_factors = self.init_params.get("V", None)
          self.u_biases = self.init_params.get("Bu", None)
          self.i_biases = self.init_params.get("Bi", None)

     #==============================================
     # Khởi tạo tham số model
     #==============================================

     def _init(self):
          """Khởi tạo ngẫu nhiên các ma trận latent factor và bias.
               - u_factors, i_factors: phân phối chuẩn N(0, 0.01²) (giá trị nhỏ giúp mô hình hội tụ nhanh hơn khi bắt đầu)
               - u_biases, i_biases: khởi tạo bằng 0 (để ban đầu dự đoán = global_mean)
          """
          # Tạo bộ sinh số ngẫu nhiên với seed xác định
          rng = np.random.RandomState(self.seed)

          # Chỉ khởi tạo nếu chưa có (tránh ghi đè pre-trained weights)
          if self.u_factors is None:
               self.u_factors = rng.normal(
                    loc = 0.0, 
                    scale = 0.01, 
                    size = (self.num_users, self.k)
               ).astype(DTYPE)

          if self.i_factors is None:
               self.i_factors = rng.normal(
                    loc = 0.0, 
                    scale = 0.01, 
                    size = (self.num_items, self.k)
               ).astype(DTYPE)

          if self.u_biases is None:
               self.u_biases = np.zeros(self.num_users, dtype = DTYPE)

          if self.i_biases is None:
               self.i_biases = np.zeros(self.num_items, dtype = DTYPE)

          if not self.use_bias:
               self.global_mean = DTYPE(0.0)
          else:
               self.global_mean = DTYPE(self.global_mean)
     #==============================================
     # Phương thức học: fit() và _fit_sgd()
     #==============================================

     def fit(self, train_set, val_set = None):
          """Huấn luyện MF trên tập dữ liệu train
          
          Luồng thực thi:
               fit()
               |-   Recommender.fit() -> gán num_users, num_items, uid_map,...
               |-   _init() -> khởi tạo u_factors, i_factors, biases
               └─   _fit_sgd() -> vòng lặp SGD cập nhật trọng số
               
          Parameters
          ----------
          train_set: Dataset
               Tập dữ liệu train
          val_set: Dataset, Optional
               Tập kiểm định cho early stopping
               
          Returns
          -------
          self: MF
               Trả về self để hỗ trợ method chaining
          """

          # Gọi lớp cha thiết lập metadata chung
          super().fit(train_set, val_set)

          # Khởi tạo ma trận trọng số 
          self._init()

          # Chạy thuật toán nếu model được phép train
          if self.trainable:
               self._fit_sgd(train_set, val_set)

          return self

     def _fit_sgd(self, train_set, val_set = None):
          """Vòng lặp Stochastic Gradient Descent để update tham số MF
          
          Algorithm
          ----------
          Với mỗi epoch
               Với mỗi rating (u, i, r_ui) trong tập train:
                    1. Tính điểm dự đoán: r̂_ui = μ + b_u + b_i + p_u · q_i
                    2. Tính sai số: e_ui  = r_ui - r̂_ui
                    3. Cập nhật bias:
                         b_u ← b_u + γ(e_ui - λ·b_u)b_i ← b_i + γ(e_ui - λ·b_i) 
                    4. Cập nhật latent factors
                         p_u ← p_u + γ(e_ui·q_i - λ·p_u)  [Lưu q_i cũ]
                         q_i ← q_i + γ(e_ui·p_u - λ·q_i)  [Lưu p_u cũ]
          
          Parameters
          ----------
          train_set: Dataset
               Tập train. Phải có thuộc tính uir_tuple (u_indices, i_indices, ratings)
          val_set: Dataset, Optional
               Tập kiểm định để tính RMSE nếu early_stop = True
          """

          #Lấy tham số cục bộ
          lr = self.learning_rate # γ
          reg = self.lambda_reg # λ
          mu = self.global_mean # μ

          #Aliases for matrix
          P = self.u_factors # Ma trận latent factor của users (num_users * k)
          Q = self.i_factors # Ma trận latent factor của items (num_items * k)
          bu = self.u_biases # Vector bias của users (num_users, )
          bi = self.i_biases # Vector bias của items (num_items, )

          #Lấy list các rating
          u_indices, i_indices, ratings = train_set.uir_tuple

          # Follow best RMSE for early stopping
          best_val_rmse = float("inf")
          no_improve = 0 # Số epoch liên tiếp không cải thiện

          rng = np.random.RandomState(self.seed)

          for epoch in range(1, self.max_iter + 1):
               # Xáo trộn thứ tự xem rating trong mỗi epoch (SGD cần ngẫu nhiên)
               
               perm = rng.permutation(len(ratings))

               #====================================
               # Lặp SGD qua từng rating
               # Cập nhật trọng số cho 1 mẫu (user, item, rating) mỗi lần
               #====================================
               for idx in perm:
                    u = int(u_indices[idx]) # user idx
                    i = int(i_indices[idx]) # item idx
                    r = float(ratings[idx]) # rating thực tế r_ui

                    # Tính điểm dự đoán 
                    # r̂_ui = μ + b_u + b_i + p_u^T · q_i
                    r_hat = mu
                    if self.use_bias:
                         r_hat += bu[u] + bi[i]
                    r_hat += np.dot(P[u], Q[i]) #tích vô hướng p_u . q_i

                    # Tính sai số e_ui
                    e = r - r_hat

                    # Cập nhật bias 
                    if self.use_bias:
                         # b_u ← b_u + γ · (e_ui - λ · b_u)
                         bu[u] += lr * (e - reg * bu[u])
                         # b_i ← b_i + γ · (e_ui - λ · b_i)
                         bi[i] += lr * (e - reg * bi[i])

                    # Cập nhật latent factors
                    # Phải lưu p_u cũ trước khi update để tính q_i mới
                    pu_old = P[u].copy()

                    # p_u ← p_u + γ · (e_ui · q_i - λ · p_u)
                    P[u] += lr * (e * Q[i] - reg * P[u])
                    # q_i ← q_i + γ · (e_ui · p_u_cũ - λ · q_i)
                    Q[i] += lr * (e * pu_old - reg * Q[i])

               #====================================
               # Log tiến độ sau mỗi epoch
               #====================================
               if self.verbose or self.early_stop:
                    train_rmse = self._compute_rmse(train_set)
                    log_msg = f"Epoch {epoch:3d}/{self.max_iter} | Train RMSE: {train_rmse:.4f}"

                    if val_set is not None:
                         val_rmse = self._compute_rmse(val_set)
                         log_msg += f" | Val RMSE: {val_rmse:.4f}"
                    else:
                         val_rmse = train_rmse

                    if self.verbose:
                         print(log_msg)

                    # Early stopping
                    if self.early_stop:
                         if val_rmse < best_val_rmse - 1e-4:
                              best_val_rmse = val_rmse
                              no_improve = 0
                         else:
                              no_improve += 1
                              if no_improve >= 5:
                                   if self.verbose:
                                        print(f"Early stopping tại epoch {epoch}. "
                                              f"Val RMSE tốt nhất: {best_val_rmse:.4f}")
                                   break
               lr *= 0.95

     def _compute_rmse(self, dataset):
          """Tính Root Mean Squared Error trên 1 tập data
          
          Parameters
          ----------
          dataset: Dataset
               Tập dữ liệu cần tính RMSE
          
          Returns
          -------
          float
               Giá trị RMSE
          """
          u_indices, i_indices, ratings = dataset.uir_tuple
          squared_errors = []

          for u, i, r in zip(u_indices, i_indices, ratings):
               u, i = int(u), int(i)
               r_hat = self.global_mean
               
               if self.use_bias:
                    r_hat += self.u_biases[u] + self.i_biases[i]

               r_hat += np.dot(self.u_factors[u], self.i_factors[i])
               squared_errors.append((float(r) - r_hat) ** 2)

          return float(np.sqrt(np.mean(squared_errors)))

     #==============================================
     # Phương thức dự đoán: score()
     #==============================================

     def score(self, user_idx, item_idx = None):
          """Dự đoán điểm số cho cặp (user, item) theo MF
          
          Công thức: r̂_ui = μ + b_u + b_i + p_u^T · q_i
          
          Parameters
          ----------
          user_idx: int
               Chỉ số của user (sau khi ánh xạ từ raw ID)
          item_idx: int, optional, default: None
               Chỉ số của item
               - Nếu None: return np.ndarray điểm của tất cả items
               - Nếu có: return 1 scalar điểm cho cặp (user, item) cụ thể
               
          Returns
          -------
          float hoặc np.ndarray
               - Scalar nếu item_idx được truyền vào
               - np.ndarray shape (num_items, ) nếu item_idx = None
          
          Raises
          ------
          ScoreException
               Khi item_idx được chỉ định nhưng không có trong tập train
          """
          self._check_is_fitted()
          
          # Nếu item_idx xác định: tính điểm 1 cặp cụ thể
          if item_idx is not None:
               if not self.knows_item(item_idx):
                    raise ScoreException(
                         f"Không thể dự đoán cho item {item_idx} vì không có trong tập train."
                    )

               # r̂_ui = μ + b_u + b_i + p_u · q_i
               item_score = float(self.global_mean)
               if self.use_bias:
                    item_score += float(self.i_biases[item_idx])
                    if self.knows_user(user_idx):
                         item_score += float(self.u_biases[user_idx])

               if self.knows_user(user_idx):
                    item_score += float(
                         np.dot(self.u_factors[user_idx], self.i_factors[item_idx])
                    )

               return item_score

          # Trường hợp item_idx = None: tính điểm cho tất cả items

          # Công thức vector: scores = μ · 1 + b_i + b_u + Q · p_u
          # Trong đó
          #    μ · 1: scalar cộng vào toàn bộ vector
          #    b_i: vector bias của tất cả items, shape (num_items, )
          #    b_u: scalar bias của user này, cộng toàn bộ
          #    Q · p_u: tích ma trận-vector, shape (num_items, )
          #             Q shape (num_items, k) * p_u shape (k, )
          known_item_scores = self.global_mean + self.i_biases.copy()

          if self.knows_user(user_idx):
               if self.use_bias:
                    known_item_scores += self.u_biases[user_idx]
               # np.dot(Q, p_u): tính điểm tương đồng user với toàn bộ items
               known_item_scores += self.i_factors.dot(self.u_factors[user_idx])

          return known_item_scores.astype(np.float64)

     #=============================================
     # ANNMixin
     #=============================================

     def get_vector_measure(self):
          """Phép đo khoảng cách khi so sánh vector MF
           
          Returns
          --------
          str
               Hằng số MEASURE_DOT = "dot product aka. inner product"
          """
          return MEASURE_DOT

     def get_user_vectors(self):
          """Return ma trận vector đặc trưng của tất cả users
          
          Returns
          -------
          np.ndarray, shape (num_users, k) hoặc (num_users, k + 1)
               Ma trận latent factor của users
          """
          user_vectors = self.u_factors
          if self.use_bias:
               # Ghép thêm cột 1 để encode bias: p_u_extended = [p_u | 1]
               # Khi dot với q_i_extend = [q_i | b_i], tích = p_u . q_i + b_i
               ones = np.ones((user_vectors.shape[0], 1), dtype=user_vectors.dtype)
               user_vectors = np.concatenate([user_vectors, ones], axis = 1)
          return user_vectors

     def get_item_vectors(self):
          """Trả về ma trận vector đặc trưng tất cả items
          
          Returns
          -------
          np.ndarray, shape (num_items, k) hoặc (num_items, k + 1)
               Ma trận latent factor của items.
          """
          item_vectors = self.i_factors
          if self.use_bias:
               #Ghép thêm cột i_biases để encdoe bias: q_i_extend = [q_i | b_i]
               biases = self.i_biases.reshape(-1, 1)
               item_vectors = np.concatenate([item_vectors, biases], axis = 1)
          return item_vectors