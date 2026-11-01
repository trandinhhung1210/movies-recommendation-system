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
