# Rà soát nội dung — bản nâng cấp

## Vấn đề ở bản trước
1. 38 trang, nhiều ý lặp giữa flow, OOP và pattern.
2. Ví dụ Recall/NDCG thay relevant set giữa các bước, khó theo dõi.
3. UML tổng thể quá nhỏ khi đưa nguyên hình lên slide.
4. Số liệu split được trình bày nhưng thiếu benchmark MF; output Service là giả định.
5. Phần Service chưa có kết quả kiểm thử riêng.

## Đã thay đổi
- Bản hiện tại gồm 42 trang, tổ chức theo kiến trúc → split → metric → OOP → bằng chứng → Service.
- Giữ R={A,C,F}, top-3=[B,A,D] xuyên suốt; tính rõ DCG, IDCG rồi so bốn ranking.
- Vẽ lại UML bằng TikZ: BaseMethod/StratifiedSplit, RankingMetric/Recall/NDCG, dependency của App.
- Làm rõ split theo user, xử lý singleton, lọc unknown và ảnh hưởng đến population đánh giá.
- Đổi mọi số liệu chạy trên dữ liệu thật sang seed 3005, khớp main.py. Không trộn số seed42 cũ.
- Chạy MF thật, ghi JSON cấu hình/kết quả và output sau save/load.
- Chạy lại 22 kiểm tra Evaluation; thêm 15 kiểm tra Service.
- OOP gắn với property, ABC, inheritance và compute(); Strategy áp dụng ở metric. App được giải thích theo Facade/composition/injection.
- Nêu rõ candidate policy Service khác Evaluation và các trường hợp lỗi không được retry.
- Giữ template, poster, bốn thư mục layer; không sửa code project.

## Chưa được khẳng định
- Không có benchmark Cornac cùng protocol.
- Không tuyên bố độ ổn định nhiều seed, khả năng cold-start hoặc đánh giá theo thời gian.
- Không coi các ví dụ poster là output model hay giao diện đã triển khai.
- 37 kiểm tra đạt chỉ bao phủ các hành vi được viết trong hai script, không phải full test suite của project.

## Kiểm tra bản xuất
Biên dịch XeLaTeX, kiểm tra cảnh báo tràn khung/ký tự, render toàn bộ 32 trang và rà bố cục. Các script và kết quả đi kèm giúp kiểm chứng số liệu độc lập.
