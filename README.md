# Movie Recommendation System

Hệ thống gợi ý phim dựa trên bộ dữ liệu **MovieLens**, được xây dựng theo hướng phân lớp để tách biệt việc đọc dữ liệu, huấn luyện mô hình, đánh giá và phục vụ gợi ý.

## 1. Tổng quan & Quick Specs

- **Tên dự án:** Movie Recommendation System
- **Mục tiêu:** gợi ý danh sách phim phù hợp cho một user dựa trên lịch sử
  tương tác (user, movie, rating).
- **Dataset:** MovieLens `ml-latest-small`, lưu trong thư mục [`data/`](data/).
- **Quy mô dữ liệu:** 100.836 ratings từ 610 user; metadata gồm 9.742 phim,
  trong đó 9.724 phim xuất hiện trong `ratings.csv`.
- **Mô hình chính:** Matrix Factorization (MF) tự triển khai.
- **Phương pháp đánh giá:** `StratifiedSplit`, giữ lại ít nhất một tương tác của mỗi user
  trong tập train; user chỉ có một tương tác sẽ không được đưa vào tập test.
- **Metrics:** `Recall@10` và `NDCG@10`, tổng hợp theo macro-average trên
  các user có relevant item trong tập test.
- **Chế độ sử dụng:** chạy huấn luyện và gợi ý trực tiếp qua terminal.
- **Benchmark bổ sung:** `compare.py` có thể dùng để so sánh MF tự triển khai
  với MF của thư viện Cornac; nội dung này không thuộc protocol chính được
  trình bày trong report.

Luồng xử lý chính:

```text
MovieLens CSV
    ↓
Data Reader / Dataset Loader
    ↓
StratifiedSplit (train/test, test_size=0.2)
    ↓
Matrix Factorization
    ↓
Recall@10, NDCG@10
    ↓
Recommendation Service (CLI)
```

## 2. Cấu trúc thư mục (Project Structure)

```text
.
├── data/
│   ├── ratings.csv          # Lịch sử đánh giá của user
│   ├── movies.csv           # Tên và thể loại phim
│   ├── links.csv            # Liên kết MovieLens/IMDb/TMDB
│   └── README.txt
├── implement/
│   ├── data/                # Reader, Dataset và các exception dữ liệu
│   ├── datasets/            # Loader cho dataset MovieLens
│   ├── eval_methods/        # Chia dữ liệu và quy trình đánh giá
│   ├── experiment/          # Chạy experiment và lưu kết quả
│   ├── metrics/             # Recall, NDCG và các metric xếp hạng
│   ├── models/
│   │   ├── recommender.py   # Interface/chức năng chung của recommender
│   │   └── mf/              # Matrix Factorization
│   ├── serving/             # Luồng train, load model và phục vụ request
│   └── utils/               # Hàm tiện ích dùng chung
├── tests/                   # Unit test cho data, model, experiment và serving
├── main.py                  # Chương trình chạy gợi ý chính
├── compare.py               # Benchmark MF nội bộ và Cornac MF
├── requirements.txt         # Danh sách dependency
└── report/                  # Báo cáo kỹ thuật, design document và UML
```

Các lớp được tổ chức theo các tầng:

1. **Data layer:** đọc và kiểm tra dữ liệu tương tác, chuẩn hóa định dạng `UIR`.
2. **Dataset layer:** cung cấp loader cho `ratings.csv` và `movies.csv`;
   `tags.csv` và `links.csv` chưa được sử dụng trong pipeline hiện tại.
3. **Evaluation layer:** tạo train/test split, loại item chưa biết trong
   train khỏi candidate set và tính các metric xếp hạng.
4. **Model layer:** huấn luyện, lưu, load và sinh điểm dự đoán bằng MF.
5. **Experiment layer:** điều phối việc đánh giá một hoặc nhiều model.
6. **Serving layer:** nhận `user_id`, số lượng phim cần gợi ý và hiển thị tên phim từ metadata.
   Khi chạy CLI, model được train và lưu tạm trong thư mục tạm của phiên chạy,
   sau đó được load để phục vụ các request.

## 3. Cài đặt môi trường (Setup & Installation)

### Yêu cầu

- Python 3.x
- `pip`
- Chạy các lệnh từ thư mục gốc của project.
- Dữ liệu MovieLens `ml-latest-small` được đặt đúng trong thư mục `data/`

### Cài đặt

Từ thư mục gốc của project:

```bash
python -m venv .venv
```

Kích hoạt virtual environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Cài đặt các dependency:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Các thư viện chính gồm `numpy`, `pandas`, `scipy` và `cornac`.

## 4. Hướng dẫn chạy chương trình (Usage / How-to-Run)

### Chạy hệ thống gợi ý

```bash
python main.py
```

Chương trình sẽ:

1. Đọc dữ liệu từ `data/ratings.csv` và metadata từ `data/movies.csv`.
2. Chia dữ liệu theo user với seed mặc định `3005` (mặc định 20% mỗi user
   vào test, nhưng luôn giữ ít nhất một tương tác trong train).
3. Huấn luyện mô hình Matrix Factorization.
4. In kết quả đánh giá trên tập test.
5. Yêu cầu nhập:
   - `user_id`: mã user có trong dữ liệu.
   - số lượng phim muốn gợi ý: một số nguyên dương.

Nhập `q` tại lời nhắc để thoát chương trình.

Ví dụ:

```text
Nhập user_id, hoặc q để thoát: 1
Nhập số lượng phim muốn gợi ý: 10
```

### Chạy benchmark bổ sung

Để tham khảo so sánh MF tự triển khai với MF của Cornac trên cùng các split
(không phải kết quả của protocol chính trong report):

```bash
python compare.py
```

Benchmark chạy với latent dimension `k` lần lượt là `10`, `20`, `50` và các
seed `1`, `42`, `3005`, sau đó in chi tiết và trung bình ± độ lệch chuẩn của
`Recall@10`, `NDCG@10`, thời gian train và thời gian ranking.

### Quy ước đánh giá

- `StratifiedSplit` chia theo từng user với `test_size=0.2`, seed mặc định
  `3005`, và giữ lại lịch sử train cho user.
- Rating từ `4.0` trở lên được xem là relevant (binary relevance).
- Các item user đã thấy trong train bị loại khỏi candidate set; item không xuất
  hiện trong train có thể bị loại trước khi chấm.
- `Recall@10` và `NDCG@10` được tính theo từng user rồi lấy macro-average.
- Pipeline hiện tại bỏ qua `timestamp`, nên đây không phải đánh giá dự báo theo
  thứ tự thời gian.

### Sử dụng dataset khác

Loader MovieLens cho phép truyền đường dẫn file khi dùng trong Python:

```python
from implement.datasets import movielens

ratings = movielens.load_feedback("path/to/ratings.csv")
movies = movielens.load_movies("path/to/movies.csv")
```

File rating cần có đúng các cột `userId`, `movieId`, `rating` và metadata phim
cần có `movieId`, `title`, `genres`.

## 5. Hướng dẫn chạy kiểm thử (Running Tests)

Chạy toàn bộ unit test:

```bash
python -m unittest discover -s tests -p "test*.py"
```
