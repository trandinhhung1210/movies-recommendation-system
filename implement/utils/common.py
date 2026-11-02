import numpy as np
import numbers



def validate_format(fmt: str, valid_formats: list) -> str:
    "Kiểm tra input data format có trong danh sách formats cho phép không"
    fmt_upper = fmt.upper()
    valid_upper = [f.upper() for f in valid_formats]
    if fmt_upper not in valid_upper:
        raise ValueError(f"Định dạng fmt = '{fmt}' không hợp lệ. Các dịnh dạng được hỗ trợ: {valid_formats}")

    return fmt_upper

def estimate_batches(n: int, batch_size: int) -> int:
    "Tính số batch cần thiết để duyệt hết n phần tử"
    if batch_size <= 0:
        raise ValueError(f"batch_size phải là số nguyên dương lớn hơn 0.")
    return int(np.ceil(n / batch_size))

def clip(val, min_val: float, max_val: float):
    "Ép rating trong khoảng cho phép"
    return np.clip(val, min_val, max_val)

def sigmoid(val):
    return 1.0 / (1.0+np.exp(-val))


def get_rng(seed):
    if seed is None:
        return np.random.mtrand._rand
    if isinstance(seed, (numbers.Integral, np.integer )):
        return np.random.RandomState(seed)

    if isinstance(seed, np.random.RandomState):
        return seed

    raise ValueError(f"Không thể tạo RandomState từ seed = '{seed}' ")

def scale(values, target_min: float, target_max: float, source_min = None, source_max = None):
    "Scale mảng số có giá trị thuộc [source_min, source_max] sang [target_min, target_max]."
    values = np.asarray(values)
    if source_min is None:
        source_min = np.min(values)
    if source_max is None:
        source_max = np.max(values)
    if source_max == source_min:
        return np.full_like(values, target_min)

    norm_values = (values - source_min)/(source_max - source_min)

    return norm_values*(target_max - target_min) + target_min


def safe_indexing(X, indices):
    "Cắt mảng chung cho cả list, Numpy hoặc pandas"
    if hasattr(X, "shape"):
        return X[indices]
    return [X[idx] for idx in indices]

def intersects(x, y):
    "Tìm tập giao của 2 mảng x và y"
    x = np.asarray(x)
    return x[np.isin(x,y)]

def excepts(x, y):
    "Trả về phần tử thuộc x và không thuộc y"
    x = np.asarray(x)
    return x[np.isin(x,y, invert= True)]
