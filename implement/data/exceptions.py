"""Custom Exception hierarchy for Recommendation System (Data Layer).
Demonstrating OOP inheritance and robust error handling.
"""


class RecommendationSystemError(Exception):
    """Lớp cơ sở cho toàn bộ các ngoại lệ trong hệ thống gợi ý."""
    pass


class DataFormatError(RecommendationSystemError):
    """Ngoại lệ xảy ra khi định dạng dữ liệu đầu vào không hợp lệ.
    
    Ví dụ:
    - Thiếu cột trong file ratings (cần ít nhất User, Item, Rating).
    - Cột Rating không thể ép kiểu sang số thực (float).
    """
    def __init__(self, message: str, line_num: int = None, line_content: str = None):
        super().__init__(message)
        self.line_num = line_num
        self.line_content = line_content

    def __str__(self):
        msg = super().__str__()
        if self.line_num is not None:
            msg += f" (Dòng {self.line_num}: '{self.line_content}')"
        return msg


class EmptyDataError(RecommendationSystemError):
    """Ngoại lệ xảy ra khi dữ liệu đầu vào rỗng hoặc rỗng sau khi lọc (filter)."""
    pass


class UserNotFoundError(RecommendationSystemError):
    """Ngoại lệ xảy ra khi truy vấn một User ID chưa từng xuất hiện trong tập huấn luyện (Unknown User)."""
    def __init__(self, raw_uid: str):
        super().__init__(f"User ID không tồn tại trong hệ thống: '{raw_uid}'")
        self.raw_uid = raw_uid


class ItemNotFoundError(RecommendationSystemError):
    """Ngoại lệ xảy ra khi truy vấn một Movie/Item ID chưa từng xuất hiện trong tập huấn luyện (Unknown Item)."""
    def __init__(self, raw_iid: str):
        super().__init__(f"Movie/Item ID không tồn tại trong hệ thống: '{raw_iid}'")
        self.raw_iid = raw_iid
