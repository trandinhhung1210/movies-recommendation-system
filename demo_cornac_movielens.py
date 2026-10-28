"""File demo_cornac_movielens.py
Dùng để chạy thử Cornac gốc trên dữ liệu MovieLens 100K.
Giúp bạn (Thành Phát - phụ trách Data Layer) nhìn thấy chính xác:
1. Cornac gốc làm những gì?
2. Bản đơn giản hóa của bạn chỉ cần làm những gì?
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import cornac
from cornac.data import Reader, Dataset
from cornac.eval_methods import RatioSplit
from cornac.models import MF
from cornac.metrics import RMSE, Recall, NDCG

print("=" * 60)
print("1. DATA LAYER - ĐỌC FILE VỚI READER")
print("=" * 60)
# Đường dẫn file MovieLens 100K đã tải về máy bạn
ml_file = r"C:\Users\thanh\.cornac\ml-100k\u.data"

# Reader đọc dữ liệu từ file
reader = Reader()
feedback_data = reader.read(fpath=ml_file, fmt="UIR", sep="\t")

print(f"- Tổng số dòng tương tác đọc được: {len(feedback_data)}")
print(f"- 3 dòng đầu tiên đọc được từ file: {feedback_data[:3]}")
print("  -> Nhận xét: Dữ liệu lúc này chỉ là list các tuple dạng chuỗi: ('userId', 'movieId', rating)")

print("\n" + "=" * 60)
print("2. DATA LAYER - XÂY DỰNG DATASET (PHẦN TRỌNG TÂM CỦA BẠN)")
print("=" * 60)
# Lấy thử 5,000 dòng để demo trực quan và nhanh gọn
sample_data = feedback_data[:5000]
dataset = Dataset.from_uir(sample_data)

print(f"- Số lượng Users duy nhất: {dataset.num_users}")
print(f"- Số lượng Movies duy nhất: {dataset.num_items}")
print(f"- Số lượng Đánh giá: {dataset.num_ratings}")

print("\n* BẢNG ÁNH XẠ ID (MAPPING):")
print("  + 3 User đầu tiên:")
for raw_id, idx in list(dataset.uid_map.items())[:3]:
    print(f"      Raw User ID '{raw_id}'  -->  Mapped Index: {idx}")

print("  + 3 Movie đầu tiên:")
for raw_id, idx in list(dataset.iid_map.items())[:3]:
    print(f"      Raw Movie ID '{raw_id}' -->  Mapped Index: {idx}")

print("\n* MA TRẬN TƯƠNG TÁC THƯA (SCIPY CSR MATRIX):")
matrix = dataset.csr_matrix
print(f"  + Kích thước ma trận (Users x Movies): {matrix.shape}")
print(f"  + Số phần tử khác 0: {matrix.nnz}")
print(f"  + Độ thưa (Sparsity): {100 * (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])):.2f}% (hầu hết là 0)")

print("\n* BỘ SINH DỮ LIỆU ĐỂ HUẤN LUYEN (BATCH ITERATORS):")
# uir_iter: Cắt batch gồm (batch_users, batch_items, batch_ratings)
for batch_u, batch_i, batch_r in dataset.uir_iter(batch_size=3, shuffle=False):
    print(f"  + Ví dụ 1 batch uir_iter (kích thước 3):")
    print(f"      User Indices:   {batch_u}")
    print(f"      Item Indices:   {batch_i}")
    print(f"      Rating Values:  {batch_r}")
    break

# uij_iter: Cắt batch cho BPR gồm (user, item_thích, item_âm_chưa_xem)
for batch_u, batch_i, batch_j in dataset.uij_iter(batch_size=3, shuffle=False):
    print(f"  + Ví dụ 1 batch uij_iter (Negative Sampling):")
    print(f"      User Indices:      {batch_u}")
    print(f"      Pos Item (Đã xem): {batch_i}")
    print(f"      Neg Item (Chưa xem): {batch_j}")
    break

print("\n" + "=" * 60)
print("3. CÁC TẦNG TIẾP THEO SỬ DỤNG DATA LAYER CỦA BẠN NHƯ THẾ NÀO?")
print("=" * 60)
# Đây là phần của các bạn khác trong nhóm:
# - Bạn Thái (Evaluation) sẽ dùng RatioSplit để chia dataset
eval_method = RatioSplit(data=sample_data, test_size=0.2, seed=42, verbose=False)

# - Bạn Hưng (Model) sẽ huấn luyện model MF từ train_set mà Data layer cung cấp
mf_model = MF(k=10, max_iter=10, learning_rate=0.01, verbose=False, seed=42)

# - Bạn Phi (Experiment) sẽ ghép nối chạy thử nghiệm và in bảng kết quả
cornac.Experiment(
    eval_method=eval_method,
    models=[mf_model],
    metrics=[RMSE(), Recall(k=10), NDCG(k=10)],
    verbose=False
).run()

print("\n-> CHẠY THỬ NGHIỆM CORNAC THÀNH CÔNG RỰC RỠ!")
