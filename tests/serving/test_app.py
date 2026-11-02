import unittest

from implement.serving.app import App


class FakeModel:
    name = "FakeModel"

    def recommend(self, user_id, k):
        return ["1", "2"][:k]


class TestApp(unittest.TestCase):
    def test_serve_request_outputs_item_titles(self):
        output = []
        app = App(
            data=[],
            model=FakeModel(),
            eval_method=None,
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
            eval_method=None,
            item_metadata={"1": {"title": "Toy Story (1995)"}},
        )
        app._served_model = FakeModel()

        with self.assertRaisesRegex(KeyError, "item_id '2'"):
            app._serve_request("1", 2)


if __name__ == "__main__":
    unittest.main()
