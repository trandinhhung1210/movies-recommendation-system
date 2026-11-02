NUM_FMT = "{:.4f}"


def _table_format(data, headers=None, index=None, extra_spaces=0):
    rows = [list(row) for row in data]
    if headers is not None:
        rows = [list(headers), *rows]
    if index is not None:
        labels = ["", *index] if headers is not None else index
        rows = [[label, *row] for label, row in zip(labels, rows)]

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
        self.model_name = model_name
        self.metric_avg_results = metric_avg_results
        self.metric_user_results = metric_user_results

    def __str__(self):
        headers = list(self.metric_avg_results.keys())
        data = [[NUM_FMT.format(v) for v in self.metric_avg_results.values()]]
        return _table_format(data, headers, index=[self.model_name])


class ExperimentResult(list):
    def __str__(self):
        headers = list(self[0].metric_avg_results.keys())
        data = [
            [NUM_FMT.format(result.metric_avg_results[metric]) for metric in headers]
            for result in self
        ]
        index = [result.model_name for result in self]
        return _table_format(data, headers, index)