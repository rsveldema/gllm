import csv
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.widgets import Button

from visualize import (
    find_expert_metrics,
    parser_warning,
    plot_expert_metrics,
    plot_metrics,
    read_completed_metrics,
    read_metrics,
)
import pytest

pytestmark = pytest.mark.smoke


class VisualizeTests(unittest.TestCase):
    columns = (
        "epoch", "elapsed_seconds", "train_loss", "validation_loss",
        "train_qa_loss", "validation_qa_loss", "train_perplexity",
        "validation_perplexity", "validation_qa_accuracy", "learning_rate",
        "parser_warnings", "tree_sitter_fallbacks", "parse_timeout_warnings",
    )

    def write_metrics(
        self, path: Path, value: float, parser_warnings: float = 0,
        tree_sitter_fallbacks: float = 0, parse_timeout_warnings: float = 0,
    ) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.columns)
            writer.writeheader()
            row = {column: value for column in self.columns}
            row["parser_warnings"] = parser_warnings
            row["tree_sitter_fallbacks"] = tree_sitter_fallbacks
            row["parse_timeout_warnings"] = parse_timeout_warnings
            writer.writerow(row)

    def test_all_experts_discovers_and_plots_each_expert(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_metrics(root / "focused-tools.metrics.csv", 1)
            self.write_metrics(root / "focused-math.metrics.csv", 2)
            self.write_metrics(root / "focused-base-basic-prose.metrics.csv", 3)
            self.write_metrics(root / "focused-base-tool-backed-mathematics.metrics.csv", 4)
            self.write_metrics(root / "focused-base-logic-dispatch-tools.metrics.csv", 5)
            self.write_metrics(root / "curriculum.metrics.csv", 4)

            paths = find_expert_metrics(root)
            self.assertEqual(
                list(paths),
                [
                    "base · basic prose",
                    "base · logic dispatch tools",
                    "base · tool backed mathematics",
                    "math",
                    "tools",
                ],
            )
            output = root / "experts.png"
            plot_expert_metrics(
                {name: read_metrics(path) for name, path in paths.items()},
                "epoch",
                output,
                "Experts",
            )

            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_all_experts_requires_at_least_one_expert_log(self) -> None:
        with (
            TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "no focused training metrics"),
        ):
            find_expert_metrics(Path(directory))

    def test_all_experts_skips_logs_without_completed_epochs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_metrics(root / "focused-base-basic-prose.metrics.csv", 1)
            empty = root / "focused-agents.metrics.csv"
            empty.write_text(",".join(self.columns) + "\n", encoding="utf-8")

            rows, paths = read_completed_metrics(find_expert_metrics(root))

            self.assertEqual(list(rows), ["base · basic prose"])
            self.assertEqual(list(paths), ["base · basic prose"])

    def test_all_experts_reload_button_refreshes_every_log(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "focused-tools.metrics.csv"
            self.write_metrics(path, 1)
            figure = Figure(figsize=(15, 5), layout="constrained")
            canvas = FigureCanvasAgg(figure)
            canvas.required_interactive_framework = "qt"
            canvas.manager = type("Manager", (), {"set_window_title": lambda self, title: None})()

            with (
                patch("matplotlib.pyplot.figure", return_value=figure),
                patch("matplotlib.pyplot.show"),
            ):
                plot_expert_metrics(
                    {"tools": read_metrics(path)},
                    "epoch",
                    None,
                    "Experts",
                    reload_paths={"tools": path},
                )

            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.columns)
                writer.writeheader()
                writer.writerow({column: 2 for column in self.columns})
                writer.writerow({column: 3 for column in self.columns})

            canvas.draw()
            self.assertEqual(figure.axes[1].get_yscale(), "log")
            button_axes = figure.axes[-1]
            x = int((button_axes.bbox.x0 + button_axes.bbox.x1) / 2)
            y = int((button_axes.bbox.y0 + button_axes.bbox.y1) / 2)
            canvas.callbacks.process(
                "button_press_event", MouseEvent("button_press_event", canvas, x, y, button=1),
            )
            canvas.callbacks.process(
                "button_release_event", MouseEvent("button_release_event", canvas, x, y, button=1),
            )

            self.assertEqual(list(figure.axes[0].lines[0].get_ydata()), [2, 3])
            self.assertEqual(list(figure.axes[0].lines[0].get_xdata()), [2, 3])

    def test_visualizer_warns_when_metrics_report_tree_sitter_fallbacks(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            self.write_metrics(path, 1, parser_warnings=2, tree_sitter_fallbacks=2)
            rows = read_metrics(path)
            self.assertIn("Tree-sitter fallback", parser_warning(rows))
            output = Path(directory) / "metrics.png"
            with patch("sys.stderr"):
                plot_metrics(rows, "epoch", output, "Training metrics")
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_visualizer_warns_when_metrics_report_parse_timeouts(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            self.write_metrics(path, 1, parser_warnings=3, parse_timeout_warnings=3)
            rows = read_metrics(path)
            warning = parser_warning(rows)
            self.assertIn("parse timeout", warning)
            output = Path(directory) / "metrics.png"
            stderr = io.StringIO()
            with patch("sys.stderr", stderr):
                plot_metrics(rows, "epoch", output, "Training metrics")
            self.assertIn("parse timeout", stderr.getvalue())
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_reload_button_refreshes_metrics_from_csv(self) -> None:
        columns = self.columns
        with TemporaryDirectory() as directory:
            metrics_path = Path(directory) / "metrics.csv"
            with metrics_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerow(dict.fromkeys(columns, 1))

            figure = Figure(figsize=(11, 7), layout="constrained")
            canvas = FigureCanvasAgg(figure)
            canvas.required_interactive_framework = "qt"
            canvas.manager = type(
                "Manager",
                (),
                {"set_window_title": lambda self, title: None},
            )()
            buttons = []

            def create_button(*args, **kwargs):
                button = Button(*args, **kwargs)
                buttons.append(button)
                return button

            with (
                patch("matplotlib.pyplot.figure", return_value=figure),
                patch("matplotlib.pyplot.show"),
                patch("matplotlib.widgets.Button", side_effect=create_button),
            ):
                plot_metrics(
                    read_metrics(metrics_path),
                    "epoch",
                    None,
                    "Training metrics",
                    reload_path=metrics_path,
                )

            self.assertEqual(len(figure.axes), 7)
            self.assertEqual(figure.axes[1].get_yscale(), "log")
            with metrics_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerow({
                    "epoch": 1,
                    "elapsed_seconds": 1,
                    "train_loss": 2,
                    "validation_loss": 3,
                    "train_qa_loss": 1.5,
                    "validation_qa_loss": 2.5,
                    "train_perplexity": 4,
                    "validation_perplexity": 5,
                    "validation_qa_accuracy": 0.25,
                    "learning_rate": 0.1,
                    "parser_warnings": 0,
                    "tree_sitter_fallbacks": 0,
                    "parse_timeout_warnings": 0,
                })
                writer.writerow({
                    "epoch": 2,
                    "elapsed_seconds": 2,
                    "train_loss": 1,
                    "validation_loss": 2,
                    "train_qa_loss": 0.5,
                    "validation_qa_loss": 1.5,
                    "train_perplexity": 3,
                    "validation_perplexity": 4,
                    "validation_qa_accuracy": 0.5,
                    "learning_rate": 0.05,
                    "parser_warnings": 0,
                    "tree_sitter_fallbacks": 0,
                    "parse_timeout_warnings": 0,
                })

            canvas.draw()
            button_axes = figure.axes[-1]
            x = int((button_axes.bbox.x0 + button_axes.bbox.x1) / 2)
            y = int((button_axes.bbox.y0 + button_axes.bbox.y1) / 2)
            canvas.callbacks.process(
                "button_press_event",
                MouseEvent("button_press_event", canvas, x, y, button=1),
            )
            canvas.callbacks.process(
                "button_release_event",
                MouseEvent("button_release_event", canvas, x, y, button=1),
            )

            self.assertEqual(list(figure.axes[0].lines[0].get_ydata()), [2, 1])
            self.assertEqual(list(figure.axes[0].lines[0].get_xdata()), [1, 2])
            self.assertEqual(list(figure.axes[2].lines[0].get_ydata()), [1.5, 0.5])
            self.assertEqual(list(figure.axes[2].lines[1].get_ydata()), [2.5, 1.5])
            self.assertEqual(list(figure.axes[3].lines[0].get_ydata()), [0.25, 0.5])
            self.assertEqual(list(figure.axes[4].lines[0].get_ydata()), [0.1, 0.05])


if __name__ == "__main__":
    unittest.main()
