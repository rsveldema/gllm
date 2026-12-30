from __future__ import annotations

import argparse
import csv
import json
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
    {"title": "Validation QA accuracy", "series": {
        "validation_qa_accuracy": "QA",
    }, "percent": True},
    {"title": "Learning rate", "series": {
        "adamw_learning_rate": "AdamW", "muon_learning_rate": "Muon",
    }},
)
SERIES_COLORS = {
    "Training": "#116a75", "Validation": "#8542ba", "QA": "#8542ba",
    "AdamW": "#116a75", "Muon": "#b00020",
}


def load_model_config(path: Path) -> tuple[Path, str]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in model configuration {path}: {exc}") from exc
    try:
        metrics = path.parent / config["metrics"]
        summary = (
            f"Layers: {config['layers']} · Hidden dim: {config['hidden_dim']}\n"
            f"Optimizer: {config['optimizer']} · FFN multiplier: {config['ffn_multiplier']}\n"
            f"Max generated tokens: {config['max_generated_tokens']} · Alternatives: {config['num_alternatives']}"
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid model configuration {path}: {exc}") from exc
    return metrics, summary


def find_expert_configs(directory: Path) -> dict[str, Path]:
    manifest_path = Path(__file__).resolve().parent / "configs/focused-learning-MoE.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoints = {"base": manifest["base_checkpoint"]}
    checkpoints.update(sorted(
        (Path(topic["output"]).stem.removeprefix("focused-"), topic["output"])
        for topic in manifest["topics"]
    ))
    result = {}
    for label, checkpoint in checkpoints.items():
        path = directory / f"{Path(checkpoint).stem}.config.json"
        if path.is_file():
            result[label] = path
    return result

def read_metrics(path: Path) -> list[dict[str, float | None]]:
    required = (
        "epoch", "elapsed_seconds", "parser_warnings",
        *(key for chart in CHARTS for key in chart["series"]),
    )
    breakdown = ("tree_sitter_fallbacks", "parse_timeout_warnings")
    nullable = {
        key for key in required
        if key.startswith("validation_") or key == "muon_learning_rate"
    }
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
        raise ValueError("the metrics log has no samples yet")
    return rows


def read_completed_metrics(
    paths: dict[str, Path],
    *, allow_empty: bool = False,
) -> tuple[dict[str, list[dict[str, float | None]]], dict[str, Path]]:
    completed = {}
    completed_paths = {}
    for name, path in paths.items():
        try:
            completed[name] = read_metrics(path)
        except ValueError as exc:
            if str(exc) != "the metrics log has no samples yet":
                raise
            continue
        completed_paths[name] = path
    if not completed and not allow_empty:
        raise ValueError("no focused training logs have metric samples yet")
    return completed, completed_paths


WARNING_KIND_LABELS = {
    "tree_sitter_fallback": "Tree-sitter fallback",
    "parse_timeout": "parse timeout",
    "copy_candidate_overflow": "copy candidate slot overflow",
    "context_parse_fallback": "context parse fallback",
    "rearley_warning": "Earley parser warning",
}


def _diagnostics_path(metrics_path: Path) -> Path | None:
    suffix = ".metrics.csv"
    if not metrics_path.name.endswith(suffix):
        return None
    return metrics_path.with_name(metrics_path.name[:-len(suffix)] + ".diagnostics.json")


def _diagnostics_warning_kinds(metrics_path: Path | None) -> tuple[dict[str, int], Path] | None:
    """Count parser warning kinds from the diagnostics file next to the metrics CSV."""
    if metrics_path is None:
        return None
    path = _diagnostics_path(metrics_path)
    if path is None or not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    warnings = report.get("parser_warnings")
    if not isinstance(warnings, list):
        return None
    kinds: dict[str, int] = {}
    for warning in warnings:
        if isinstance(warning, dict) and isinstance(warning.get("kind"), str):
            kind = warning["kind"]
            kinds[kind] = kinds.get(kind, 0) + 1
    return kinds, path


def parser_warning(
    rows: list[dict[str, float | None]], metrics_path: Path | None = None,
) -> str | None:
    def maximum(column: str) -> int:
        return max(
            (
                int(row[column]) for row in rows
                if row.get(column) is not None
            ),
            default=0,
        )

    diagnostics = _diagnostics_warning_kinds(metrics_path)
    if diagnostics is not None and diagnostics[0]:
        kinds, path = diagnostics
        details = ", ".join(
            f"{WARNING_KIND_LABELS.get(kind, kind)} ({count})"
            for kind, count in sorted(kinds.items())
        )
        return (
            f"WARNING: parser warnings recorded during training: {details}; "
            f"see {path.name} for the full messages"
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
            f"WARNING: {other} parser warnings of other kinds were recorded during training "
            "(see parser_warnings.log or the diagnostics file for kinds and messages)"
        )
    return "\n".join(messages) if messages else None


def _add_warning_text(figure, warning: str | None):
    if warning is None:
        return None
    return figure.text(0.5, 0.02, warning, ha="center", color="#b00020", weight="bold")


def metric_series(rows, axis, key):
    points = [(row[axis], row[key]) for row in rows if row[key] is not None]
    return [point[0] for point in points], [point[1] for point in points]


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
    warning = parser_warning(rows, reload_path)
    warning_text = _add_warning_text(figure, warning)
    if warning is not None:
        print(warning, file=sys.stderr)
    axes = figure.subplots(2, 2, sharex=True)
    x_label = "Epoch" if axis == "epoch" else "Elapsed time (s)"
    for subplot, chart in zip(axes.flat, CHARTS):
        for key, label in chart["series"].items():
            subplot.plot(*metric_series(rows, axis, key), label=label, color=SERIES_COLORS[label], marker="o", markersize=3)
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
                warning = parser_warning(refreshed_rows, reload_path)
                if warning_text is not None:
                    if warning is None:
                        warning_text.remove()
                    else:
                        warning_text.set_text(warning)
                elif warning is not None:
                    _add_warning_text(figure, warning)
                if warning is not None:
                    print(warning, file=sys.stderr)
                for subplot, chart in zip(axes.flat, CHARTS):
                    for line, key in zip(subplot.lines, chart["series"]):
                        line.set_data(*metric_series(refreshed_rows, axis, key))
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
    summaries: dict[str, str] | None = None,
    discovery_directory: Path | None = None,
) -> None:
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if output is None:
        from matplotlib import pyplot

        figure = pyplot.figure(
            figsize=(4 * len(CHARTS), 2.8 * max(1, len(experts))), layout="constrained",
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

    def warning_for(
        name: str, rows: list[dict[str, float | None]], paths: dict[str, Path] | None,
    ) -> str | None:
        return parser_warning(rows, paths.get(name) if paths is not None else None)

    warning_message = "\n".join(
        f"{name}: {warning}"
        for name, rows in experts.items()
        if (warning := warning_for(name, rows, reload_paths)) is not None
    ) or None
    expert_warning_text = _add_warning_text(figure, warning_message)
    if warning_message is not None:
        print(warning_message, file=sys.stderr)
    x_label = "Epoch" if axis == "epoch" else "Elapsed time (s)"

    def create_charts():
        if not experts:
            axes = figure.subplots(1, 1, squeeze=False)
            axes[0, 0].set_axis_off()
            axes[0, 0].text(0.5, 0.5, "Waiting for training metrics…", ha="center", va="center")
            return axes
        axes = figure.subplots(len(experts), len(CHARTS), squeeze=False, sharex="col")
        for row, (expert, rows) in enumerate(experts.items()):
            for column, chart in enumerate(CHARTS):
                subplot = axes[row][column]
                for key, label in chart["series"].items():
                    subplot.plot(
                        *metric_series(rows, axis, key),
                        label=label,
                        color=SERIES_COLORS[label],
                        marker="o",
                        markersize=2,
                    )
                if row == 0:
                    subplot.set_title(chart["title"])
                if column == 0:
                    subplot.set_ylabel(
                        f"{expert}\n{summaries[expert]}" if summaries is not None else expert,
                        rotation=0 if summaries is not None else 90,
                        ha="right" if summaries is not None else "center",
                        va="center",
                    )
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
        return axes

    axes = create_charts()

    if output is None:
        from matplotlib import pyplot

        if reload_paths is not None:
            from matplotlib.widgets import Button

            button_axes = figure.add_axes([0.88, 0.015, 0.1, 0.035])
            reload_button = Button(button_axes, "Reload")
            figure._reload_button = reload_button

            def reload_metrics(event: MouseEvent | None = None) -> None:
                nonlocal expert_warning_text, axes, experts, summaries, reload_paths
                try:
                    if discovery_directory is not None:
                        configs = find_expert_configs(discovery_directory)
                        loaded = {name: load_model_config(path) for name, path in configs.items()}
                        refreshed, refreshed_paths = read_completed_metrics({
                            name: info[0] for name, info in loaded.items() if info[0].is_file()
                        }, allow_empty=True)
                        refreshed_summaries = {name: loaded[name][1] for name in refreshed}
                    else:
                        refreshed = {
                            expert: read_metrics(reload_paths[expert])
                            for expert in experts
                        }
                        refreshed_paths = reload_paths
                        refreshed_summaries = summaries
                except (OSError, ValueError, csv.Error) as exc:
                    reload_button.label.set_text("Reload failed")
                    print(f"Could not reload expert metrics: {exc}", file=sys.stderr)
                    figure.canvas.draw_idle()
                    return

                reload_button.label.set_text("Reload")
                if list(refreshed) != list(experts) or refreshed_summaries != summaries:
                    for subplot in axes.flat:
                        subplot.remove()
                    experts = refreshed
                    summaries = refreshed_summaries
                    reload_paths = refreshed_paths
                    axes = create_charts()
                    figure.set_size_inches(4 * len(CHARTS), 2.8 * max(1, len(experts)))
                refreshed_warning = "\n".join(
                    f"{expert}: {warning}"
                    for expert, rows in refreshed.items()
                    if (warning := warning_for(expert, rows, refreshed_paths)) is not None
                ) or None
                if expert_warning_text is not None:
                    if refreshed_warning is None:
                        expert_warning_text.remove()
                        expert_warning_text = None
                    else:
                        expert_warning_text.set_text(refreshed_warning)
                elif refreshed_warning is not None:
                    expert_warning_text = _add_warning_text(figure, refreshed_warning)
                if refreshed_warning is not None:
                    print(refreshed_warning, file=sys.stderr)
                for row, (expert, rows) in enumerate(refreshed.items()):
                    for column, chart in enumerate(CHARTS):
                        subplot = axes[row][column]
                        for line, key in zip(subplot.lines, chart["series"]):
                            line.set_data(*metric_series(rows, axis, key))
                        subplot.relim()
                        subplot.autoscale_view()
                        if chart.get("percent"):
                            subplot.set_ylim(0, 1)
                figure.canvas.draw_idle()

            reload_button.on_clicked(reload_metrics)
            reload_timer = figure.canvas.new_timer(interval=10_000)
            reload_timer.add_callback(reload_metrics)
            figure._reload_timer = reload_timer
            figure.canvas.mpl_connect("close_event", lambda event: reload_timer.stop())
            reload_timer.start()
        pyplot.show()
    else:
        figure.savefig(output, dpi=160)


def main() -> None:
    arguments = argparse.ArgumentParser(description="Plot training metrics from a saved model configuration.")
    arguments.add_argument("config", nargs="?", type=Path, help="model .config.json or directory for --all-experts")
    arguments.add_argument(
        "--all-experts", action="store_true",
        help="load shared base and MoE expert metrics from METRICS directory (default: checkpoints)",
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
            directory = args.config or Path("checkpoints")
            if not directory.is_dir():
                raise ValueError(f"expert metrics path is not a directory: {directory}")
            configs = find_expert_configs(directory)
            loaded = {name: load_model_config(path) for name, path in configs.items()}
            paths = {name: info[0] for name, info in loaded.items()}
            if output is not None and output.resolve() in {
                path.resolve() for path in (*paths.values(), *configs.values())
            }:
                raise ValueError("the plot destination must differ from the input files")
            completed, completed_paths = read_completed_metrics(
                {name: path for name, path in paths.items() if path.is_file()},
                allow_empty=output is None,
            )
            plot_expert_metrics(
                completed,
                args.x_axis,
                output,
                "Focused base and expert training metrics",
                reload_paths=completed_paths,
                summaries={name: loaded[name][1] for name in completed},
                discovery_directory=directory,
            )
        else:
            config = args.config or Path("checkpoints/curriculum.config.json")
            metrics, summary = load_model_config(config)
            if output is not None and output.resolve() in {metrics.resolve(), config.resolve()}:
                raise ValueError("the plot destination must differ from the input files")
            plot_metrics(
                read_metrics(metrics),
                args.x_axis,
                output,
                f"Training metrics · {metrics.stem}\n{summary}",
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
