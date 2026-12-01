"""Add the Milestone 5 laptop benchmark to the existing comparison notebook."""

import argparse
import json
from pathlib import Path


LATENCY_TABLE = '''# Use the original Encoder Run 2 and Qwen3 run IDs for the paired Mac benchmark.
paired_run_ids = [candidates["Encoder Run 2"][0], candidates["Qwen3-0.6B"][0]]
latency_columns = {
    "common_laptop_p50_ms": "metrics.latency_p50_ms",
    "common_laptop_p95_ms": "metrics.latency_p95_ms",
    "common_laptop_mean_ms": "metrics.latency_mean_ms",
    "common_laptop_n_prompts": "tags.latency_n_prompts",
    "common_laptop_threads": "tags.latency_torch_threads",
}
required_latency_columns = [*latency_columns.values(), "tags.latency_cpu"]
paired_runs = selected.loc[paired_run_ids].reindex(columns=required_latency_columns)
if paired_runs.isna().any().any():
    raise ValueError(f"{CSV_PATH.name} is missing the Mac benchmark. Use the updated MLflow export.")

latency = paired_runs[list(latency_columns.values())].apply(pd.to_numeric)
latency.columns = list(latency_columns)
if not (paired_runs["tags.latency_cpu"].eq("arm").all()
        and latency["common_laptop_n_prompts"].eq(1_000).all()
        and latency["common_laptop_threads"].eq(6).all()):
    raise ValueError("The logged benchmark differs from the paired Mac measurements.")

comparison["historical_laptop_p95_ms"] = selected["metrics.latency_p95_ms"].drop(paired_run_ids)
comparison["historical_colab_cpu_p95_ms"] = selected["metrics.colab_cpu_latency_p95_ms"]
comparison = comparison.join(latency)
comparison["common_laptop_latency_target"] = "Not measured on this Mac"
comparison.loc[paired_run_ids, "common_laptop_latency_target"] = (
    latency["common_laptop_p95_ms"].lt(100).map({True: "Met", False: "Not met"})
)
'''

LATENCY_CHART = '''# Plot the two runs measured on the same laptop with the same benchmark script.
latency_plot = comparison.loc[paired_run_ids]
latency_plot_colors = [colors[labels.index(model)] for model in latency_plot["model"]]
p95 = latency_plot["common_laptop_p95_ms"]

fig, ax = plt.subplots(figsize=(9.5, 3.6), facecolor="white")
ax.set_facecolor("white")
bars = ax.barh(latency_plot["model"], p95, color=latency_plot_colors, height=0.46)
ax.invert_yaxis()
ax.set_xlim(0, max(120, p95.max() * 1.22))
ax.set_xlabel("p95 response time (ms)", labelpad=10, color="#253247")
ax.axvline(100, color="#b33b38", linestyle="--", linewidth=1.6)
ax.bar_label(bars, labels=[f"{v:.1f} ms" for v in p95], padding=8,
             fontsize=12, fontweight="bold", color="#253247")
ax.xaxis.grid(True, color="#e2e8f0", linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0, pad=8, labelcolor="#253247")
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#cbd5e1")
fig.suptitle("Laptop benchmark — p95 response time", x=0.03, y=0.97, ha="left",
             fontsize=19, fontweight="bold", color="#253247")
fig.text(0.03, 0.87, "Same Mac · CPU · 6 threads · 1,000 prompts per model · Target < 100 ms",
         ha="left", fontsize=10, color="#5b6779")
fig.subplots_adjust(left=0.22, right=0.97, top=0.74, bottom=0.23)
fig.savefig(OUTPUT_DIR / "latency.png", dpi=250, bbox_inches="tight", facecolor="white")
plt.show()
plt.close(fig)
'''

UPLOAD_TARGET = '''    # Update the existing Milestone 5 comparison run recorded in the refreshed CSV.
    comparison_run_id = "2dd6f0c5813446cd924a82f5926e1c45"
    client = mlflow.MlflowClient()
    comparison_run = client.get_run(comparison_run_id)
    if (comparison_run.info.experiment_id != experiment.experiment_id
            or comparison_run.data.tags.get("mlflow.runName") != "milestone5_model_comparison"):
        raise RuntimeError("The run ID does not match the shared Milestone 5 comparison run.")

    for filename in files:
        client.log_artifact(comparison_run_id, str(OUTPUT_DIR / filename), artifact_path="milestone5")
    client.set_tag(comparison_run_id, "comparison_key", comparison_key)
    client.set_tag(comparison_run_id, "latency_status", "measured_encoder_run2_qwen3")
    print(f"Comparison updated. Run ID: {comparison_run_id}")
'''


def cell_text(cell):
    return "".join(cell["source"])


def locate(cells, marker):
    matches = [cell for cell in cells if marker in cell_text(cell)]
    if len(matches) != 1:
        raise ValueError(f"Expected a single notebook cell containing {marker!r}.")
    return matches[0]


def set_source(cell, source):
    cell["source"] = source.splitlines(keepends=True)
    if cell["cell_type"] == "code":
        compile(source, "milestone5_model_comparison.ipynb", "exec")
        # Clear old outputs so they do not appear under the updated code.
        cell["outputs"] = []
        cell["execution_count"] = None


def update_notebook(notebook):
    cells = notebook["cells"]
    # Use the chart cell ID to avoid adding the latency chart again on a rerun.
    if any(cell.get("id") == "pg-m5-laptop-latency" for cell in cells):
        return False

    intro = locate(cells, "## 2. Load the existing MLflow export")
    set_source(intro, cell_text(intro).replace("creates three quality charts and a comparison table",
                                              "creates the comparison table, quality charts and laptop latency chart"))

    load = locate(cells, 'CSV_NAME = "promptguard_mlflow_runs.csv"')
    source = cell_text(load)
    begin = source.index("possible_paths = ")
    end = source.index("if CSV_PATH is None:", begin)
    set_source(load, source[:begin] + '''csv_names = [CSV_NAME, "promptguard_mlflow_runs(1).csv"]
search_dirs = [Path.cwd(), Path.cwd().parent, Path.home() / "Downloads"]
possible_paths = [directory / name for directory in search_dirs for name in csv_names]
CSV_PATH = max((path for path in possible_paths if path.is_file()),
               key=lambda path: path.stat().st_mtime, default=None)
''' + source[end:])

    section = locate(cells, "## 4. Model comparison table")
    set_source(section, cell_text(section).replace(
        "The common-laptop benchmark is still pending.",
        "The paired Mac benchmark covers Encoder Run 2 and Qwen3-0.6B. The SVM and Encoder Run 1 retain their earlier measurements for reference."))
    table = locate(cells, 'comparison["historical_laptop_p95_ms"]')
    source = cell_text(table)
    begin = source.index('comparison["historical_laptop_p95_ms"]')
    end = source.index('comparison.to_csv(', begin)
    source = source[:begin] + LATENCY_TABLE + source[end:]
    source = source.replace('print("Common-laptop latency: pending for every model.")', '''latency_view = comparison.loc[paired_run_ids].set_index("model")
latency_view = latency_view[["common_laptop_p50_ms", "common_laptop_p95_ms",
                             "common_laptop_mean_ms", "common_laptop_latency_target"]]
display(latency_view.rename(columns={
    "common_laptop_p50_ms": "p50 (ms)", "common_laptop_p95_ms": "p95 (ms)",
    "common_laptop_mean_ms": "Mean (ms)", "common_laptop_latency_target": "p95 < 100 ms",
}).round(1))''')
    set_source(table, source)

    charts = locate(cells, "## 5. Quality charts")
    set_source(charts, cell_text(charts).replace(
        "The latency chart will be added after the comparable same-laptop benchmark.",
        "The fourth chart compares measured p95 latency on the same Mac."))
    history = locate(cells, "## 6. Historical references")
    position = cells.index(history)
    chart = {"cell_type": "code", "metadata": {}, "id": "pg-m5-laptop-latency"}
    set_source(chart, LATENCY_CHART)
    cells.insert(position, chart)

    interpretation = locate(cells, "## 7. Initial interpretation")
    source = cell_text(interpretation)
    source = source.replace("(before latency benchmarking and further model improvement)", "(including the paired laptop benchmark)")
    source = source.replace("The decision remains provisional until additional improvements and comparable latency measurements are available.",
                            "The decision remains provisional pending model improvements and the final selection.")
    source = source.replace("- The previously reported Colab CPU latency values can be compared provisionally between the neural models, but the project's final latency criterion uses the same laptop for all candidates.",
                            "- On the same Mac, Encoder Run 2 measured 37.3 ms p95 and meets the latency target. Qwen3-0.6B measured 182.4 ms p95. The other candidates lack a measurement from this paired benchmark.")
    set_source(interpretation, source)

    rules = locate(cells, 'decision_rules = """')
    set_source(rules, cell_text(rules).replace("Common-laptop latency is pending.",
        "The paired Mac benchmark for Encoder Run 2 and Qwen3 uses 1,000 prompts and six CPU threads. See latency.png and model_comparison.csv.")
        .replace('"false_block_rate.png", "macro_f1.png"]', '"false_block_rate.png", "macro_f1.png", "latency.png"]'))

    upload_doc = locate(cells, "## 8. Save the comparison in MLflow")
    set_source(upload_doc, '''## 8. Save the comparison in MLflow

After reviewing the results, set `UPLOAD_TO_MLFLOW = True` and run the cell below in the project `.venv`. It updates the existing `milestone5_model_comparison` run with the current files under `Artifacts → milestone5`, including `latency.png`.
''')
    upload = locate(cells, "UPLOAD_TO_MLFLOW = False")
    source = cell_text(upload).replace('"false_block_rate.png", "macro_f1.png"]',
                                       '"false_block_rate.png", "macro_f1.png", "latency.png"]')
    begin = source.index('    query = ')
    end = source.rindex('\nelse:')
    set_source(upload, source[:begin] + UPLOAD_TARGET + source[end:])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    if not update_notebook(notebook):
        print("The latency update is already present.")
        return
    # Write the updated notebook to a temporary file before replacing the original.
    temp_path = args.notebook.with_suffix(".ipynb.tmp")
    temp_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    temp_path.replace(args.notebook)
    print(f"Latency update applied to {args.notebook}.")


if __name__ == "__main__":
    main()
