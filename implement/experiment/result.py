from collections.abc import Mapping
from math import isfinite
from numbers import Real


NUM_FMT = "{:.4f}"


def _table_format(data, headers=None, index=None, extra_spaces=0):
    rows = [list(row) for row in data]
    if not rows:
        raise ValueError("Không thể format bảng rỗng.")
    if headers is not None:
        headers = list(headers)
        if not headers:
            raise ValueError("Headers không được rỗng.")
        if any(len(row) != len(headers) for row in rows):
            raise ValueError("Số cột dữ liệu không khớp với headers.")
        rows = [headers, *rows]
    if index is not None:
        index = list(index)
        expected = len(rows) - (1 if headers is not None else 0)
        if len(index) != expected:
            raise ValueError("Số lượng index không khớp với dữ liệu.")
        labels = ["", *index] if headers is not None else index
        rows = [[label, *row] for label, row in zip(labels, rows)]

    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Các dòng trong bảng phải có cùng số cột.")

    column_widths = [
        max(map(len, (str(row[column]) for row in rows)))
        for column in range(len(rows[0]))
    ]
    separator = " " * (extra_spaces + 5)

    def format_row(row):
        cells = (
            str(value).ljust(width) if column == 0 else str(value).rjust(width)
            for column, (value, width) in enumerate(zip(row, column_widths))
        )
        return separator.join(cells)

    return "\n".join(map(format_row, rows)) + "\n"


class Result:
    def __init__(self, model_name, metric_avg_results, metric_user_results):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name phải là chuỗi không rỗng.")
        if not isinstance(metric_avg_results, Mapping) or not metric_avg_results:
            raise ValueError("metric_avg_results phải là mapping không rỗng.")
        if not isinstance(metric_user_results, Mapping):
            raise TypeError("metric_user_results phải là mapping.")
        for metric, value in metric_avg_results.items():
            if not isinstance(metric, str) or not metric:
                raise ValueError("Tên metric phải là chuỗi không rỗng.")
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("Giá trị metric phải là số hữu hạn.")

        self.model_name = model_name
        self.metric_avg_results = dict(metric_avg_results)
        self.metric_user_results = dict(metric_user_results)

    def __str__(self):
        headers = list(self.metric_avg_results.keys())
        data = [[NUM_FMT.format(v) for v in self.metric_avg_results.values()]]
        return _table_format(data, headers, index=[self.model_name])


class ExperimentResult(list):
    def __init__(self, results=()):
        super().__init__()
        self.extend(results)

    @staticmethod
    def _validate_result(result):
        if not isinstance(result, Result):
            raise TypeError("ExperimentResult chỉ nhận đối tượng Result.")

    def append(self, result):
        self._validate_result(result)
        super().append(result)

    def extend(self, results):
        results = list(results)
        for result in results:
            self._validate_result(result)
        super().extend(results)

    def __str__(self):
        if not self:
            return "Không có kết quả.\n"
        headers = list(self[0].metric_avg_results.keys())
        if any(list(result.metric_avg_results.keys()) != headers for result in self):
            raise ValueError("Các Result phải có cùng danh sách metric theo cùng thứ tự.")
        data = [
            [NUM_FMT.format(result.metric_avg_results[metric]) for metric in headers]
            for result in self
        ]
        index = [result.model_name for result in self]
        return _table_format(data, headers, index)