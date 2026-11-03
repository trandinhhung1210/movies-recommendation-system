class Result:
    """Lưu tên model, điểm trung bình và điểm từng user."""

    def __init__(self, model_name, metric_avg_results, metric_user_results):
        self.model_name = model_name
        self.metric_avg_results = metric_avg_results
        self.metric_user_results = metric_user_results
