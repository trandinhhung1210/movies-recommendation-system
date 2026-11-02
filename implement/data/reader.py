"""Class Reader: Đọc và tiền xử lý dữ liệu thô từ file (MovieLens CSV/TSV).
Tuân thủ nguyên lý Đơn trách nhiệm (Single Responsibility Principle) và xử lý ngoại lệ.
"""

import os
from collections import Counter
from typing import List, Tuple, Optional, Set
from .exceptions import DataFormatError, EmptyDataError
from implement.utils.common import validate_format, get_rng

class Reader:
    """Class chịu trách nhiệm đọc dữ liệu từ file đĩa và lọc sơ bộ."""

    def __init__(
        self,
        min_user_freq: int = 1,
        min_item_freq: int = 1,
        bin_threshold: Optional[float] = None,
        encoding: str = "utf-8",
        errors: Optional[str] = None,
    ):
        """Khởi tạo đối tượng Reader.
        
        Args:
            min_user_freq: Số tương tác tối thiểu của một user để được giữ lại.
            min_item_freq: Số tương tác tối thiểu của một item để được giữ lại.
            bin_threshold: Ngưỡng để nhị phân hóa rating (>= threshold thành 1.0, ngược lại 0.0).
            encoding: Bảng mã đọc file (mặc định 'utf-8').
            errors: Cách xử lý lỗi decode khi đọc file.
        """
        self.min_user_freq = max(1, min_user_freq)
        self.min_item_freq = max(1, min_item_freq)
        self.bin_threshold = bin_threshold
        self.encoding = encoding
        self.errors = errors

    def read(self,
             fpath: str,
             fmt: str = "UIR",
             sep: str = ',',
             skip_line : int = 0
            ) -> list:
        fmt = validate_format(fmt, ["UIR", "UIRT"])
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Không tìm thấy file: {fpath}")


        record = []
        with open(fpath, mode = 'r', encoding = self.encoding, errors = self.errors) as file:
            for _ in range(skip_line):
                file.readline()

            for line_idx, line in enumerate(file, start = skip_line + 1):
                line = line.strip()
                if not line or line[0] == "#":
                    continue

                tokens = [t.strip() for t in line.split(sep)]

                if len(tokens) < 3:
                    raise DataFormatError(f"Thiếu cột dữ liệu(cần ít nhất 3 cột)", line_num = line_idx, line_content = line)

                uid, iid, raw_rating = tokens[0], tokens[1], tokens[2]

                try:
                    rating = float(raw_rating)
                except ValueError:
                    raise DataFormatError(f"Rating: {raw_rating} không phải là 1 số hợp lệ", line_num = line_idx, line_content = line)
                
                record.append((uid, iid, rating))

        if not record:
            raise EmptyDataError(f"file {fpath} không có dữ liệu hợp lệ")

        record = self._filter(record)
        return record

    def _filter(self, tuples: list) -> list:
        if not tuples:
            return []

        #1. Nhị phân hóa nếu bin_threshold khác None
        if self.bin_threshold is not None:
            new_tuples = []
            for u, i, r in tuples:
                bin_r = 1.0 if r >= self.bin_threshold else 0.0
                new_tuples.append((u, i, bin_r))
            tuples = new_tuples

        if self.min_user_freq > 1 or self.min_item_freq > 1:
            user_counts = Counter(t[0] for t in tuples)
            item_counts = Counter(t[1] for t in tuples)

            tuples = [
                t for t in tuples
                if user_counts[t[0]] >= self.min_user_freq
                and item_counts[t[1]] >= self.min_item_freq
            ]

        return tuples