from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.backend_bases import MouseEvent


CHARTS = (
    {"title": "Cross-entropy loss", "series": {"train_loss": "Training", "validation_loss": "Validation"}},
    {
        "title": "Masked-node perplexity",
        "series": {"train_perplexity": "Training", "validation_perplexity": "Validation"},
        "yscale": "log",
    },
    {"title": "QA loss", "series": {
        "train_qa_loss": "Training", "validation_qa_loss": "Validation",
    }},
    {"title": "Validation QA accuracy", "series": {
        "validation_qa_accuracy": "QA",
    }, "percent": True},
    {"title": "Learning rate", "series": {"learning_rate": "Training"}},
)
SERIES_COLORS = {"Training": "#116a75", "Validation": "#8542ba", "QA": "#8542ba"}


def find_expert_metrics(directory: Path) -> dict[str, Path]:
    paths = sorted(directory.glob("focused-*.metrics.csv"))
    result: dict[str, Path] = {}
    for path in paths:
        name = path.name.removeprefix("focused-").removesuffix(".metrics.csv")
        if name.startswith("base-"):
            label = f"base · {name.removeprefix('base-').replace('-', ' ')}"
        elif name == "base":
            label = "base"
        else:
            label = name
        result[label] = path
    if not result:
        raise ValueError(f"no focused training metrics found in {directory}")

    def order(item: tuple[str, Path]) -> tuple[int, str]:
        label, _ = item
        if label.startswith("base · ") or label == "base":
            return (0, label)
        return (1, label)

    return dict(sorted(result.items(), key=order))

def read_metrics(path: Path) -> list[dict[str, float | None]]:
    required = (
        "epoch", "elapsed_seconds", "parser_warnings",
        *(key for chart in CHARTS for key in chart["series"]),
    )
    breakdown = ("tree_sitter_fallbacks", "parse_timeout_warnings")
    keys = (*required, *breakdown)
    nullable = {key for chart in CHARTS if chart.get("allow_empty") for key in chart["series"]}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or ())
        missing = set(required).difference(fieldnames)
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        rows = []
        for record in reader:
            if any(record[key] is None or (record[key] == "" and key not in nullable) for key in required):
                raise ValueError(f"incomplete metrics on CSV line {reader.line_num}")
            values = {key: float(record[key]) if record[key] != "" else math.nan for key in required}
            for key in breakdown:
                if key not in fieldnames or record[key] is None or record[key] == "":
                    values[key] = 0.0
                else:
                    values[key] = float(record[key])
            if not all(math.isfinite(values[key]) for key in ("epoch", "elapsed_seconds")):
                raise ValueError(f"invalid axis values on CSV line {reader.line_num}")
            rows.append({key: value if math.isfinite(value) else None for key, value in values.items()})
    if not rows:
        raise ValueError("the metrics log has no completed epochs yet")
    return rows


def read_completed_metrics(
    paths: dict[str, Path],
) -> tuple[dict[str, list[dict[str, float | None]]], dict[str, Path]]:
    completed = {}
    completed_paths = {}
    for name, path in paths.items():
        try:
            completed[name] = read_metrics(path)
        except ValueError as exc:
            if str(exc) != "the metrics log has no completed epochs yet":
                raise
            continue
        completed_paths[name] = path
    if not completed:
        raise ValueError("no focused training logs have completed an epoch yet")
    return completed, completed_paths


def parser_warning(rows: list[dict[str, float | None]]) -> str | None:
    def maximum(column: str) -> int:
        return max(
            (
                int(row[column]) for row in rows
                if row.get(column) is not None
            ),
            default=0,
        )

    fallbacks = maximum("tree_sitter_fallbacks")
    timeouts = maximum("parse_timeout_warnings")
    other = max(0, maximum("parser_warnings") - fallbacks - timeouts)
    messages = []
    if fallbacks > 0:
        messages.append(
            f"WARNING: Tree-sitter fallback was used during training ({fallbacks} warnings)"
        )
    if timeouts > 0:
        messages.append(
            f"WARNING: Parser parse timeout warnings were recorded during training ({timeouts} warnings)"
        )
    if other > 0:
        messages.append(
            "WARNING: Parser warnings (Tree-sitter fallback or parse timeout) "
            f"were recorded during training ({other} warnings)"
        )
    return "\n".join(messages) if messages else None


def _add_warning_text(figure, warning: str | None):
    if warning is None:
        return None
    return figure.text(0.5, 0.02, warning, ha="center", color="#b00020", weight="bold")


def plot_metrics(
    rows: list[dict[str, float | None]],
    axis: str,
    output: Path | None,
    title: str,
    reload_path: Path | None = None,
) -> None:
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if output is None:
        from matplotlib import pyplot

        figure = pyplot.figure(figsize=(11, 9), layout="constrained")
        if figure.canvas.required_interactive_framework is None:
            pyplot.close(figure)
            raise RuntimeError("no desktop display or interactive backend is available; use --output to export")
        figure.canvas.manager.set_window_title(title)
    else:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(11, 9), layout="constrained")
        FigureCanvasAgg(figure)
    figure.suptitle(title)
    warning_text = _add_warning_text(figure, parser_warning(rows))
    if warning_text is not None:
        print(parser_warning(rows), file=sys.stderr)
    axes = figure.subplots(3, 2, sharex=True)
    x_values = [row[axis] for row in rows]
    x_label = "Epoch" if axis == "epoch" else "Elapsed time (s)"
    for subplot, chart in zip(axes.flat, CHARTS):
        for key, label in chart["series"].items():
            values = [row[key] for row in rows]
            subplot.plot(x_values, values, label=label, color=SERIES_COLORS[label], marker="o", markersize=3)
        subplot.set_title(chart["title"], loc="left")
        subplot.set_yscale(chart.get("yscale", "linear"))
        subplot.grid(axis="y", alpha=0.25)
        if chart.get("percent"):
            subplot.set_ylim(0, 1)
            subplot.yaxis.set_major_formatter(PercentFormatter(1))
        if len(chart["series"]) > 1:
            subplot.legend()
    if axis == "epoch":
        axes[-1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.supxlabel(x_label)
    if output is None:
        if reload_path is not None:
            from matplotlib.widgets import Button

            button_axes = figure.add_axes([0.88, 0.015, 0.1, 0.04])
            reload_button = Button(button_axes, "Reload")
            figure._reload_button = reload_button

            def reload_metrics(event: MouseEvent) -> None:
                try:
                    refreshed_rows = read_metrics(reload_path)
                except (OSError, ValueError, csv.Error) as exc:
                    reload_button.label.set_text("Reload failed")
                    print(
                        f"Could not reload training metrics: {exc}",
                        file=sys.stderr,
                    )
                    event.canvas.draw_idle()
                    return

                reload_button.label.set_text("Reload")
                warning = parser_warning(refreshed_rows)
                if warning_text is not None:
                    if warning is None:
                        warning_text.remove()
                    else:
                        warning_text.set_text(warning)
                elif warning is not None:
                    _add_warning_text(figure, warning)
                if warning is not None:
                    print(warning, file=sys.stderr)
                refreshed_x_values = [row[axis] for row in refreshed_rows]
                for subplot, chart in zip(axes.flat, CHARTS):
                    for line, key in zip(subplot.lines, chart["series"]):
                        line.set_data(
                            refreshed_x_values,
                            [row[key] for row in refreshed_rows],
                        )
                    subplot.relim()
                    subplot.autoscale_view()
                    if chart.get("percent"):
                        subplot.set_ylim(0, 1)
                if axis == "epoch":
                    axes[-1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
                event.canvas.draw_idle()

            reload_button.on_clicked(reload_metrics)
        pyplot.show()
    else:
        figure.savefig(output, dpi=160)


def plot_expert_metrics(
    experts: dict[str, list[dict[str, float | None]]],
    axis: str,
    output: Path | None,
    title: str,
    reload_paths: dict[str, Path] | None = None,
) -> None:
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if output is None:
        from matplotlib import pyplot

        figure = pyplot.figure(
            figsize=(4 * len(CHARTS), 2.8 * len(experts)), layout="constrained",
        )
        if figure.canvas.required_interactive_framework is None:
            pyplot.close(figure)
            raise RuntimeError("no desktop display is available; use --output to export")
        figure.canvas.manager.set_window_title(title)
    else:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(4 * len(CHARTS), 2.8 * len(experts)), layout="constrained")
        FigureCanvasAgg(figure)

    figure.suptitle(title)
    warning_message = "\n".join(
        f"{name}: {warning}"
        for name, rows in experts.items()
        if (warning := parser_warning(rows)) is not None
    ) or None
    expert_warning_text = _add_warning_text(figure, warning_message)
    if warning_message is not None:
        print(warning_message, file=sys.stderr)
    axes = figure.subplots(len(experts), len(CHARTS), squeeze=False, sharex="col")
    x_label = "Epoch" if axis == "epoch" else "Elapsed time (s)"
    for row, (expert, rows) in enumerate(experts.items()):
        x_values = [record[axis] for record in rows]
        for column, chart in enumerate(CHARTS):
            subplot = axes[row][column]
            for key, label in chart["series"].items():
                subplot.plot(
                    x_values,
                    [record[key] for record in rows],
                    label=label,
                    color=SERIES_COLORS[label],
                    marker="o",
                    markersize=2,
                )
            if row == 0:
                subplot.set_title(chart["title"])
            if column == 0:
                subplot.set_ylabel(expert)
            subplot.set_yscale(chart.get("yscale", "linear"))
            subplot.grid(axis="y", alpha=0.25)
            if chart.get("percent"):
                subplot.set_ylim(0, 1)
                subplot.yaxis.set_major_formatter(PercentFormatter(1))
            if len(chart["series"]) > 1:
                subplot.legend(fontsize="small")
            if axis == "epoch":
                subplot.xaxis.set_major_locator(MaxNLocator(integer=True))
            if row == len(experts) - 1:
                subplot.set_xlabel(x_label)

    if output is None:
        from matplotlib import pyplot

        if reload_paths is not None:
            from matplotlib.widgets import Button

            button_axes = figure.add_axes([0.88, 0.015, 0.1, 0.035])
            reload_button = Button(button_axes, "Reload")
            figure._reload_button = reload_button

            def reload_metrics(event: MouseEvent) -> None:
                try:
                    refreshed = {
                        expert: read_metrics(reload_paths[expert])
                        for expert in experts
                    }
                except (OSError, ValueError, csv.Error) as exc:
                    reload_button.label.set_text("Reload failed")
                    print(f"Could not reload expert metrics: {exc}", file=sys.stderr)
                    event.canvas.draw_idle()
                    return

                reload_button.label.set_text("Reload")
                refreshed_warning = "\n".join(
                    f"{expert}: {warning}"
                    for expert, rows in refreshed.items()
                    if (warning := parser_warning(rows)) is not None
                ) or None
                if expert_warning_text is not None:
                    if refreshed_warning is None:
                        expert_warning_text.remove()
                    else:
                        expert_warning_text.set_text(refreshed_warning)
                elif refreshed_warning is not None:
                    _add_warning_text(figure, refreshed_warning)
                if refreshed_warning is not None:
                    print(refreshed_warning, file=sys.stderr)
                for row, (expert, rows) in enumerate(refreshed.items()):
                    refreshed_x = [record[axis] for record in rows]
                    for column, chart in enumerate(CHARTS):
                        subplot = axes[row][column]
                        for line, key in zip(subplot.lines, chart["series"]):
                            line.set_data(refreshed_x, [record[key] for record in rows])
                        subplot.relim()
                        subplot.autoscale_view()
                        if chart.get("percent"):
                            subplot.set_ylim(0, 1)
                event.canvas.draw_idle()

            reload_button.on_clicked(reload_metrics)
        pyplot.show()
    else:
        figure.savefig(output, dpi=160)


def main() -> None:
    arguments = argparse.ArgumentParser(description="Plot training metrics from a CSV log.")
    arguments.add_argument("metrics", nargs="?", type=Path)
    arguments.add_argument(
        "--all-experts", action="store_true",
        help="load base and expert focused-*.metrics.csv files from METRICS directory (default: checkpoints)",
    )
    arguments.add_argument("--output", type=Path, help="export the plot to a file instead of opening a window")
    arguments.add_argument(
        "--x-axis", choices=("epoch", "elapsed_seconds"), default="epoch",
        help="plot by epoch or elapsed time",
    )
    args = arguments.parse_args()
    output = args.output
    try:
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
        if args.all_experts:
            directory = args.metrics or Path("checkpoints")
            if not directory.is_dir():
                raise ValueError(f"expert metrics path is not a directory: {directory}")
            paths = find_expert_metrics(directory)
            if output is not None and output.resolve() in {path.resolve() for path in paths.values()}:
                raise ValueError("the plot destination must differ from the input logs")
            completed, completed_paths = read_completed_metrics(paths)
            plot_expert_metrics(
                completed,
                args.x_axis,
                output,
                "Focused base and expert training metrics",
                reload_paths=completed_paths,
            )
        else:
            metrics = args.metrics or Path("checkpoints/curriculum.metrics.csv")
            if output is not None and output.resolve() == metrics.resolve():
                raise ValueError("the plot destination must differ from the input log")
            plot_metrics(
                read_metrics(metrics),
                args.x_axis,
                output,
                f"Training metrics · {metrics.stem}",
                reload_path=metrics,
            )
    except ImportError as exc:
        arguments.exit(1, f"Matplotlib is required to visualize training metrics: {exc}\n")
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        arguments.exit(1, f"Could not visualize training metrics: {exc}\n")
    if output is not None:
        print(output)


if __name__ == "__main__":
    main()
