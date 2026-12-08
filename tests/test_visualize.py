import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.widgets import Button

from visualize import plot_metrics, read_metrics


class VisualizeTests(unittest.TestCase):
    def test_reload_button_refreshes_metrics_from_csv(self) -> None:
        columns = (
            "epoch",
            "elapsed_seconds",
            "train_loss",
            "validation_loss",
            "train_completion_loss",
            "validation_completion_loss",
            "train_qa_loss",
            "validation_qa_loss",
            "train_perplexity",
            "validation_perplexity",
            "validation_completion_accuracy",
            "validation_qa_accuracy",
            "learning_rate",
        )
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
            with metrics_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerow({
                    "epoch": 1,
                    "elapsed_seconds": 1,
                    "train_loss": 2,
                    "validation_loss": 3,
                    "train_completion_loss": 2.5,
                    "validation_completion_loss": 3.5,
                    "train_qa_loss": 1.5,
                    "validation_qa_loss": 2.5,
                    "train_perplexity": 4,
                    "validation_perplexity": 5,
                    "validation_completion_accuracy": 0.5,
                    "validation_qa_accuracy": 0.25,
                    "learning_rate": 0.1,
                })
                writer.writerow({
                    "epoch": 2,
                    "elapsed_seconds": 2,
                    "train_loss": 1,
                    "validation_loss": 2,
                    "train_completion_loss": 1.5,
                    "validation_completion_loss": 2.5,
                    "train_qa_loss": 0.5,
                    "train_perplexity": 3,
                    "validation_perplexity": 4,
                    "validation_completion_accuracy": 0.75,
                    "learning_rate": 0.05,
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
            self.assertEqual(list(figure.axes[2].lines[0].get_ydata()), [2.5, 1.5])
            self.assertEqual(list(figure.axes[3].lines[1].get_ydata()), [2.5, None])
            self.assertEqual(list(figure.axes[4].lines[0].get_ydata()), [0.5, 0.75])
            self.assertEqual(list(figure.axes[4].lines[1].get_ydata()), [0.25, None])


if __name__ == "__main__":
    unittest.main()
