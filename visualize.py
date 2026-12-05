from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


CHARTS = (
    {"title": "Cross-entropy loss", "series": {"train_loss": "Training", "validation_loss": "Validation"}},
    {"title": "Masked-node perplexity", "series": {"train_perplexity": "Training", "validation_perplexity": "Validation"}},
    {"title": "Validation accuracy", "series": {"validation_accuracy": "Validation"}, "percent": True},
    {"title": "Learning rate", "series": {"learning_rate": "Training"}},
)

def read_metrics(path: Path) -> list[dict[str, float | None]]:
    keys = ("epoch", "elapsed_seconds", *(key for chart in CHARTS for key in chart["series"]))
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(keys).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        rows = []
        for record in reader:
            if any(record[key] in ("", None) for key in keys):
                raise ValueError(f"incomplete metrics on CSV line {reader.line_num}")
            values = {key: float(record[key]) for key in keys}
            if not all(math.isfinite(values[key]) for key in ("epoch", "elapsed_seconds")):
                raise ValueError(f"invalid axis values on CSV line {reader.line_num}")
            rows.append({key: value if math.isfinite(value) else None for key, value in values.items()})
    if not rows:
        raise ValueError("the metrics log has no completed epochs yet")
    return rows


def plot_metrics(rows: list[dict[str, float | None]], axis: str, output: Path | None, title: str) -> None:
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if output is None:
        from matplotlib import pyplot

        figure = pyplot.figure(figsize=(11, 7), layout="constrained")
        if figure.canvas.required_interactive_framework is None:
            pyplot.close(figure)
            raise RuntimeError("no desktop display or interactive backend is available; use --output to export")
        figure.canvas.manager.set_window_title(title)
    else:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(11, 7), layout="constrained")
        FigureCanvasAgg(figure)
    figure.suptitle(title)
    axes = figure.subplots(2, 2, sharex=True)
    colors = {"Training": "#116a75", "Validation": "#8542ba"}
    x_values = [row[axis] for row in rows]
    x_label = "Epoch" if axis == "epoch" else "Elapsed time (s)"
    for subplot, chart in zip(axes.flat, CHARTS):
        for key, label in chart["series"].items():
            values = [row[key] for row in rows]
            subplot.plot(x_values, values, label=label, color=colors[label], marker="o", markersize=3)
        subplot.set_title(chart["title"], loc="left")
        subplot.grid(axis="y", alpha=0.25)
        if chart.get("percent"):
            subplot.set_ylim(0, 1)
            subplot.yaxis.set_major_formatter(PercentFormatter(1))
        if len(chart["series"]) > 1:
            subplot.legend()
    if axis == "epoch":
        axes[1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.supxlabel(x_label)
    if output is None:
        pyplot.show()
    else:
        figure.savefig(output, dpi=160)


def main() -> None:
    arguments = argparse.ArgumentParser(description="Plot training metrics from a CSV log.")
    arguments.add_argument("metrics", nargs="?", type=Path, default=Path("checkpoints/curriculum.metrics.csv"))
    arguments.add_argument("--output", type=Path, help="export the plot to a file instead of opening a window")
    arguments.add_argument(
        "--x-axis", choices=("epoch", "elapsed_seconds"), default="epoch",
        help="plot by epoch or elapsed time",
    )
    args = arguments.parse_args()
    output = args.output
    try:
        if output is not None and output.resolve() == args.metrics.resolve():
            raise ValueError("the plot destination must differ from the input log")
        rows = read_metrics(args.metrics)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
        plot_metrics(rows, args.x_axis, output, f"Training metrics · {args.metrics.stem}")
    except ImportError as exc:
        arguments.exit(1, f"Matplotlib is required to visualize training metrics: {exc}\n")
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        arguments.exit(1, f"Could not visualize training metrics: {exc}\n")
    if output is not None:
        print(output)


if __name__ == "__main__":
    main()
