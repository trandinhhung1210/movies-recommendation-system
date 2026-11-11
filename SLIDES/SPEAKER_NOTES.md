# Gợi ý thuyết trình

32 trang phù hợp một bản trình bày đầy đủ. Nếu chỉ có 10–12 phút cho phần cá nhân, chọn các slide 2–4, 6–7, 9–13, 16, 18–19, 23–26, 28–29, 31–32; giữ những trang còn lại để trả lời câu hỏi. Không cần đọc toàn bộ text trên slide.

## Data Layer
- **2 (Vai trò cầu nối):** Nhấn mạnh khoảng cách giữa dữ liệu vật lý trên đĩa (chuỗi ký tự rời rạc, dòng tiêu đề, nhiễu) và không gian ma trận số học trong RAM (chỉ số 0-indexed liên tục, mảng 32-bit tối ưu, ma trận thưa). Data Layer đóng vai trò cầu nối giải quyết khoảng cách này.
- **3 (Kiến trúc phân gói):** 3 gói chính: `implement.data` (vùng lõi Reader, Dataset, Exceptions), `implement.datasets` (loader MovieLens chuyên biệt), `implement.utils` (tiện ích không trạng thái).
- **4 (Reader pipeline):** 5 bước tuần tự: kiểm tra đường dẫn/định dạng $\to$ đọc luồng từng dòng $\to$ kiểm tra cú pháp ($\ge 3$ cột, ép float) $\to$ nhị phân hóa điểm theo $\tau_b$ $\to$ lọc tần suất $c_U, c_I$ bằng `Counter`.
- **5 (ID Mapping):** Mô hình MF cần chỉ số nguyên $0 \le u < |U|$ và $0 \le i < |I|$. `Dataset.from_uir()` gán index liên tục tăng dần. Python 3.7+ bảo toàn thứ tự chèn của key nên `item_ids[idx]` chính là raw ID gốc mà không cần lưu thêm dict ngược.
- **6 (Dense vs. CSR):** Trực quan hóa ma trận MovieLens 100k: Dense ngốn 23.73 MB, trong khi SciPy CSR chỉ tốn 0.81 MB (giảm >96.5% RAM). `csr_matrix.getrow(u).indices` lấy phim đã xem tức thời phục vụ lọc seen items.
- **7 (Batch Generators):** Áp dụng Iterator pattern với `yield`: `idx_iter` (chia lô chỉ số), `uir_iter` (cắt lô point-wise cho SGD), `uij_iter` (sinh bộ ba $(u, i^+, j^-)$ cho BPR). Rejection sampling lấy mẫu âm với cơ chế phòng thủ gán $-1$ khi user đã xem hết catalog.
- **8 (Hệ thống ngoại lệ):** Phân cấp kế thừa từ `RecommendationSystemError`. `DataFormatError` ghi đè `__str__` in kèm số thứ tự dòng và nội dung lỗi, hỗ trợ debug ngay trên tệp hàng trăm ngàn dòng.
- **9 (Design Patterns):** Factory Method: `from_uir()` tạo mới mapping cho train; `__init__()` nhận mapping có sẵn cho test để tránh lệch index. Lazy initialization cho `csr_matrix` và `user_data` giúp `test_set` và quá trình huấn luyện MF không chịu chi phí tạo cấu trúc dữ liệu không dùng tới.
- **10 (Hybrid Storage):** 3 trụ cột lưu trữ: Dict (mapping $O(1)$), NumPy 32-bit (duyệt tuần tự SGD cache CPU tối ưu), CSR/user_data (tra cứu seen items). Đánh đổi thêm ~2 MB RAM để cả pha train và serve đạt tốc độ tối đa.
- **11 (OOP, SOLID & Test):** Tóm tắt 4 trụ cột OOP, nguyên tắc SRP, Dependency Injection (`load_feedback(reader)`). Báo cáo 16/16 kiểm tra tự động đạt từ `check_data_layer.py`.

## Evaluation
- **2:** Hỏi người nghe ranking nào hợp lý hơn. Cả hai chỉ tìm được A, nhưng đặt A đầu danh sách nên được ghi nhận. Dẫn vào hai metric.
- **3:** Model đã fit có thể tính score và rank. Evaluation chuẩn bị dữ liệu trước fit và chấm ranking sau fit; Service đưa model ra sử dụng.
- **4:** Constructor StratifiedSplit gọi split rồi build. evaluate là phương thức kế thừa; không cần viết lại pipeline trong subclass.
- **5:** Raw ID và internal index khác nhau. Build test độc lập có thể làm cùng ID mang index khác; vì vậy dùng mapping từ train. Ba thống kê rating được bổ sung trên đối tượng train_set trong BaseMethod, không sửa dataset.py.
- **6:** Mục tiêu hiện tại là warm-start. Split theo user giữ lịch sử để học và một phần để đánh giá. Đây không phải stratification theo mức rating.
- **7:** Giải thích lần lượt user có 10, 5, 2, 1 interaction. max(1,...) giữ test cho user có ít nhất 2; min(n-1,...) giữ ít nhất 1 train. Singleton chỉ vào train. Seed chỉ tái lập khi thứ tự input và implementation giữ nguyên.
- **8:** User có trong train không đảm bảo từng item đều có trong train. Filtering làm hẹp population được đo; phải báo số bị loại.
- **9:** Candidates lấy từ train catalog và bỏ seen của user. Relevant lấy từ test sau lọc, rating >=4. Không dùng test rating để sắp xếp ranking.
- **10:** Recall là 1/3 vì relevant set có ba item, không phải vì K=3. Có thể hỏi nếu R có 6 item mà vẫn chỉ hit A thì Recall bằng 1/6.
- **11:** Chỉ A đóng góp DCG; A ở vị trí 2 nên trọng số là 1/log2(3). Rating 4 và 5 không có gain khác nhau trong implementation này.
- **12:** IDCG là best possible cho chính số relevant đó. Với ba relevant và K=3, tổng là 2.1309. Chuẩn hóa ra 0.2961.
- **13:** Đẩy A lên đầu chỉ tăng NDCG; thay B/D bằng thêm relevant item tăng cả hai. Đây là lý do chọn hai metric bổ sung nhau.
- **14:** evaluate fit model, gọi transform, chấm từng user rồi trả (Result,None). transform hiện không cung cấp thêm quy trình học trong baseline. User không có positive test bị bỏ, không gán điểm 0. Macro-average không để user nhiều ratings lấn át user ít ratings.
- **15–16:** ABC là abstraction, các lớp con là inheritance, lời gọi compute là polymorphism, _k/property/validation là encapsulation theo API Python. Strategy là cách diễn giải thiết kế metric: thay đổi thuật toán chấm qua object có cùng contract. Không gọi StratifiedSplit là injected Strategy.
- **17–18:** Cấu hình khớp main.py. Dùng 3005, không trộn số đếm từ seed42 cũ. 837 interactions đã bị lọc khi build; vì vậy diagnostics ở evaluator có thể ghi unknown_item_interactions=0 mà không mâu thuẫn.
- **19:** Recall trung bình khoảng 1.99% không có nghĩa 1.99% users nhận được phim đúng. Đây là trung bình tỷ lệ relevant được tìm lại của từng user. NDCG không phải accuracy và không so trị số trực tiếp với Recall.
- **20:** Test doubles kiểm tra behavior có đáp án biết trước; MF thật cung cấp benchmark tích hợp. Hai loại bằng chứng không thay thế nhau.
- **21:** Không dùng một lần chạy để tuyên bố model tốt hơn. Muốn so với Cornac phải giữ dataset, split, relevance threshold, candidate universe, seen-item policy và averaging tương đương.

## Service
- **22–23:** App là lớp điều phối, không chứa thuật toán scoring. UML dùng dependency nét đứt; giữ reference trong App không đồng nghĩa UML composition có sở hữu vòng đời mọi dependency.
- **24:** Chuẩn bị diễn ra một lần trong một phiên run(), nhưng chạy chương trình lần mới sẽ train lại. finally xóa served_model, TemporaryDirectory dọn file. Chưa phải kiến trúc online/offline production.
- **25:** User nhập raw ID dạng chuỗi, model tự map sang index; trả raw item IDs, App dùng metadata để hiển thị tên. Không tự map index ở CLI.
- **26:** Đây là output chạy thật với user 1, K=5 sau save/load, không phải phim chọn từ poster. Benchmark script kiểm tra đường _serve_request; test Service kiểm tra vòng run với model giả lập.
- **27:** Input sai có retry; ValueError từ recommend được App bắt. Metadata thiếu title gây KeyError và kết thúc phiên. Không tuyên bố mọi input lỗi đều được xử lý êm.
- **28:** Facade giúp main.py có một điểm vào. Injection input/output giúp cung cấp chuỗi input và thu output trong test. App không có inheritance riêng; không cần ép mỗi lớp thể hiện đủ bốn tính chất.
- **29:** Candidate policy khác nhau là hạn chế thật, không sửa source chỉ để slide đẹp. Nếu bật remove_seen cần bảo đảm model loaded vẫn có train_set/csr_matrix phù hợp. Service đang dùng model fit trên train split, chưa refit all data.
- **30–32:** Nêu nguồn code/script, chốt mỗi layer một trách nhiệm và mời câu hỏi.

## Các câu hỏi nên chuẩn bị
- **Tại sao không chỉ dùng RMSE?** Phần này đánh giá top-K ranking, nên cần đo khả năng tìm positive và vị trí của chúng; RMSE đo sai số rating là mục tiêu khác.
- **Tại sao K=10?** Đây là cấu hình hiện tại của main.py. Chưa có thử nghiệm chứng minh 10 là tối ưu; có thể đánh giá thêm nhiều K.
- **Tại sao threshold=4?** Theo định nghĩa relevance của baseline trên rating 0.5–5. Đây là lựa chọn protocol, cần giữ nhất quán khi so sánh.
- **Có data leakage không?** Train/test không trùng user–item pair; model fit trên train. Split ngẫu nhiên không bảo đảm thứ tự thời gian, nên không kết luận khả năng dự đoán tương lai.
- **Có thể đổi metric không?** Implement cùng contract RankingMetric rồi truyền vào danh sách metrics. Nếu cần metric có input khác, contract hiện tại phải được xem lại.
