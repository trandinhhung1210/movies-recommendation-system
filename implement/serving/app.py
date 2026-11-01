from .model_loader import ModelLoader


def _choose_model(model_names):
    while True:
        model_input = input(
            "\nChọn model bằng tên hoặc số thứ tự (q để thoát): "
        ).strip()
        if model_input.lower() == "q":
            return None

        if model_input.isdigit() and 1 <= int(model_input) <= len(model_names):
            return model_names[int(model_input) - 1]
        if model_input in model_names:
            return model_input
        print("Model không hợp lệ.")


def _read_recommendation_request():
    user_id = input("\nNhập user_id, hoặc q để thoát: ").strip()
    if user_id.lower() == "q":
        return None
    if not user_id:
        print("user_id không được để trống.")
        return _read_recommendation_request()

    k_input = input("Nhập số lượng phim muốn gợi ý [10]: ").strip()
    if k_input.lower() == "q":
        return None
    if not k_input:
        return user_id, 10

    try:
        k = int(k_input)
        if k <= 0:
            raise ValueError
    except ValueError:
        print("Số lượng phim phải là số nguyên dương.")
        return _read_recommendation_request()
    return user_id, k


def run_app():
    model_loader = ModelLoader()
    available_model_names = model_loader.available_model_names()

    print("Các model có thể sử dụng:")
    model_options = [f"{index}. {model_name}" for index, model_name in enumerate(available_model_names, start=1)]
    column_count = 5
    column_width = max(map(len, model_options)) + 4
    for row_start in range(0, len(model_options), column_count):
        row_options = model_options[row_start : row_start + column_count]
        print("".join(f"{option:<{column_width}}" for option in row_options).rstrip())

    while True:
        model_name = _choose_model(available_model_names)
        if model_name is None:
            print("Đã thoát ứng dụng.")
            return

        loaded_model, model_path = model_loader.load_model(model_name)
        print(f"Đã nạp {model_name} từ {model_path}")

        request = _read_recommendation_request()
        if request is None:
            print("Đã thoát ứng dụng.")
            return loaded_model
        user_id, k = request
        try:
            recommendations = loaded_model.recommend(
                user_id=user_id,
                k=k,
            )
        except ValueError as error:
            print(f"Không thể tạo gợi ý: {error}")
            continue

        print(f"\nGợi ý từ {model_name} cho user {user_id}:")
        for index, item_id in enumerate(recommendations, start=1):
            print(f"{index}. {item_id}")