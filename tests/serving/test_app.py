import unittest
from unittest.mock import patch

from implement.serving.app import App


class FakeModel:
    name = "FakeModel"

    def recommend(self, user_id, k):
        if user_id == "unknown":
            raise ValueError("User không tồn tại")
        return ["1", "2"][:k]


class FakeEvalMethod:
    def evaluate(self, **kwargs):
        return None, None


class TestApp(unittest.TestCase):
    def test_serve_request_outputs_item_titles(self):
        output = []
        app = App(
            data=[],
            model=FakeModel(),
            eval_method=FakeEvalMethod(),
            item_metadata={
                "1": {"title": "Toy Story (1995)"},
                "2": {"title": "Jumanji (1995)"},
            },
            output_fn=output.append,
        )
        app._served_model = FakeModel()

        app._serve_request("1", 2)

        self.assertEqual(
            output,
            [
                "\nGợi ý từ FakeModel cho user 1:",
                "1. Toy Story (1995)",
                "2. Jumanji (1995)",
            ],
        )

    def test_serve_request_reports_missing_item_metadata(self):
        app = App(
            data=[],
            model=FakeModel(),
            eval_method=FakeEvalMethod(),
            item_metadata={"1": {"title": "Toy Story (1995)"}},
        )
        app._served_model = FakeModel()

        with self.assertRaisesRegex(KeyError, "item_id '2'"):
            app._serve_request("1", 2)

    def test_read_request_rejects_non_numeric_k(self):
        values = iter(["1", "abc", "1", "2"])
        output = []
        app = App([], FakeModel(), FakeEvalMethod(), input_fn=lambda _: next(values), output_fn=output.append)

        self.assertEqual(app._read_recommendation_request(), ("1", 2))
        self.assertIn("số nguyên dương", output[0])

    def test_read_request_stops_on_end_of_input(self):
        app = App([], FakeModel(), FakeEvalMethod(), input_fn=lambda _: (_ for _ in ()).throw(EOFError))

        self.assertIsNone(app._read_recommendation_request())

    def test_serve_request_rejects_unknown_user(self):
        output = []
        app = App([], FakeModel(), FakeEvalMethod(), output_fn=output.append)
        app._served_model = FakeModel()

        app._serve_request("unknown", 2)

        self.assertIn("User không tồn tại", output[0])

    def test_serve_request_requires_trained_model(self):
        app = App([], FakeModel(), FakeEvalMethod())

        with self.assertRaisesRegex(RuntimeError, "Chưa có model"):
            app._serve_request("1", 1)

    def test_serve_request_rejects_invalid_k(self):
        app = App([], FakeModel(), FakeEvalMethod())
        app._served_model = FakeModel()

        with self.assertRaisesRegex(ValueError, "số nguyên dương"):
            app._serve_request("1", 0)

    def test_train_and_load_rejects_empty_data(self):
        app = App([], FakeModel(), FakeEvalMethod())

        with self.assertRaisesRegex(ValueError, "data không được rỗng"):
            app._train_and_load("/tmp")

    def test_train_and_load_rejects_incomplete_data(self):
        app = App([("1", "2")], FakeModel(), FakeEvalMethod())

        with self.assertRaisesRegex(ValueError, "dạng"):
            app._train_and_load("/tmp")

    def test_train_and_load_reports_missing_model_artifact(self):
        app = App([("1", "2", 5.0)], FakeModel(), FakeEvalMethod())

        with patch("implement.serving.app.Experiment") as experiment:
            experiment.return_value.run.return_value = None
            with self.assertRaisesRegex(FileNotFoundError, "không tạo model file"):
                app._train_and_load("/tmp")

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(TypeError):
            App([], FakeModel(), FakeEvalMethod(), input_fn=None)

        with self.assertRaises(TypeError):
            App([], FakeModel(), FakeEvalMethod(), item_metadata=[])

    def test_run_clears_served_model_when_request_fails(self):
        app = App([("1", "1", 5.0)], FakeModel(), FakeEvalMethod())
        trained_model = FakeModel()

        with patch.object(app, "_train_and_load", return_value=trained_model), \
                patch.object(app, "_read_recommendation_request", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                app.run()

        self.assertIsNone(app._served_model)


if __name__ == "__main__":
    unittest.main()
