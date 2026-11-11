# Chapter Experiment Report — đã điền kết quả

Ghi đè report/experiment_report trong project. Dữ liệu lấy từ baseline_20261111_220700_636678.zip: 18 lượt thật, ba seed. Đã tính lại mean/SD từ details.csv và kiểm tra mapping.

2.Recommend_approach giữ nguyên từng byte từ ZIP gốc theo yêu cầu. Các khẳng định gốc về giảm 50% thời gian, RMSE ổn định và nguyên nhân từ decay chưa được bộ benchmark này kiểm chứng. Phần phân tích mới nói rõ giới hạn này.

Chưa biên dịch PDF thành công do môi trường thiếu pdflatex.fmt; giữ nguyên template project. Không cần chạy lại benchmark hiện tại hay gửi screenshot để điền các bảng đã có.

## Tạo lại biểu đồ

Đặt plot_experiment_report.py tại gốc project (cùng cấp report). Chạy:

```powershell
python -m pip install matplotlib numpy
python plot_experiment_report.py experiment_outputs/baseline_20261111_220700_636678.zip
```

Script đọc details.csv, tính lại trung bình/SD và tạo ranking_quality, paired_differences, runtime_comparison trong report/experiment_report/figures, mỗi hình có PNG và PDF. Chapter sử dụng PDF vector; PNG dùng để xem nhanh. Đã kèm hình tạo từ dữ liệu thật đã gửi nên không bắt buộc chạy lại. Không sửa nội dung MF gốc.
