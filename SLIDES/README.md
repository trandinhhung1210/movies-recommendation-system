# Data + Evaluation + Service — OOP Recommendation System

Bản hiện tại gồm 65 slide: mở đầu, Data Layer (cầu nối tệp CSV $\to$ ma trận RAM, Reader, Dataset ID mapping, SciPy CSR, batch generators, ngoại lệ, patterns, OOP/SOLID), Evaluation (split, metric, OOP, thực nghiệm), Service và cảm ơn. Phần Service bám theo report với pipeline swimlane, UML package, trách nhiệm lớp, OOP/SOLID và các đánh đổi thiết kế. Giữ template Beamer Madrid xanh của Adapter_Bloxorz; biên dịch bằng XeLaTeX. `main.pdf` là bản đã biên dịch thành công.

## Cấu trúc
- `main.tex`: điểm vào, gọi từng layer.
- `preamble.tex`: template, màu, font, macro poster.
- `data_layer/`: architecture, classes (reader, mapping, sparse, generators, exceptions), design (patterns, storage, oop).
- `model_layer/`: placeholder khi ghép bài nhóm, chưa bật.
- `evaluation_layer/`: architecture, classes, design, experiments.
- `service_layer/`: architecture, classes, design, experiments.
- `opening/`, `closing/`: mở đầu, nguồn, kết luận, cảm ơn.
- `SPEAKER_NOTES.md`: gợi ý trình bày và các câu hỏi cần chuẩn bị.

## Build
Upload toàn bộ thư mục lên Overleaf hoặc máy cục bộ có XeLaTeX, chọn compiler XeLaTeX, mở `main.tex`. Font ưu tiên TeX Gyre Heros, fallback Latin Modern Sans / Noto Sans. Không dùng pdfLaTeX. Không cần kết nối mạng để lấy ảnh.

## Tái tạo kiểm thử và benchmark
Các lệnh dưới đây chạy trong thư mục chứa main.tex. Thay `/path/to/project` bằng root project có `implement/` và `data/`.

```sh
python ../report/data_layer/classes/verification/check_data_layer.py /path/to/project
python evaluation_layer/experiments/check_evaluation.py /path/to/project
python service_layer/experiments/check_service.py /path/to/project
OPENBLAS_NUM_THREADS=1 python evaluation_layer/experiments/run_mf.py /path/to/project
```

Cần môi trường Python đã cài dependencies của project (bao gồm NumPy, SciPy, pandas).
- Data Layer: 16/16 kiểm tra đạt.
- Evaluation: 22/22 kiểm tra đạt.
- Service: 15/15 kiểm tra đạt.
- Seed 3005 như main.py; test_size 0.2, threshold 4, Recall@10/NDCG@10.
- MF: 10 factors, 20 epochs, learning_rate 0.01, lambda_reg 0.02, bias bật.
- Train 80.896; test trước lọc 19.940; sau lọc 19.103; train items 8.948.
- 602 user được chấm; 8 user không có positive test còn lại.
- Recall@10 = 0.019943236339065345; NDCG@10 = 0.031889340305632466.
- Đây là một lần chạy, chưa có benchmark Cornac cùng protocol và chưa đo nhiều seed. Không suy ra độ ổn định hoặc mức tốt hơn model khác.

## Phạm vi minh họa
Poster A–F là hình do người dùng cung cấp, dùng cho ví dụ metric; không phải movie ID hoặc kết quả MF. Output Service ở slide 26 là kết quả thực được ghi trong JSON. App chỉ là CLI, không có giao diện poster.

Service hiện gọi recommend() với remove_seen=False mặc định; Evaluation loại seen items. Model phục vụ vẫn được fit trên train split, chưa refit toàn bộ dữ liệu. File model phục vụ nằm trong thư mục tạm.

UML tổng thể gốc giữ tại `evaluation_layer/architecture/figures/evaluation-uml.png`; trên slide dùng các sơ đồ TikZ tách phần để đọc được khi chiếu. Report không thay đổi.
