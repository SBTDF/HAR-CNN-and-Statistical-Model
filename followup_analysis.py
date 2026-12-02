# AI-generated with OpenAI Codex: validation-result comparison tables,
# learning-curve plots, and per-class comparison outputs in this module.
"""Compare follow-up validation runs with the preserved original CNN baseline."""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from har_data import LABELS, ROOT

BASE = ROOT / "followup"
RESULTS = BASE / "results"
PLOTS = BASE / "plots"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-id", help="Candidate to compare in learning-curve plots")
    args = parser.parse_args()
    original = json.loads((BASE / "baseline_manifest.json").read_text())
    baseline_score = original["baseline_validation_macro_f1"]
    summaries = [json.loads(path.read_text()) for path in sorted(
        RESULTS.glob("*_summary.json"))]
    rows = []
    for item in summaries:
        epoch_log = pd.read_csv(RESULTS / f"{item['experiment_id']}_epochs.csv")
        first_fifteen = epoch_log.loc[epoch_log.epoch.le(15)].sort_values(
            ["validation_macro_f1", "validation_cross_entropy", "epoch"],
            ascending=[False, True, True]).iloc[0]
        rows.append({**item, "delta_macro_f1_vs_original":
                     item["best_validation_macro_f1"] - baseline_score,
                     "best_macro_f1_within_first_15": first_fifteen.validation_macro_f1,
                     "delta_within_first_15_vs_original":
                     first_fifteen.validation_macro_f1 - baseline_score,
                     "validation_gain_at_least_0_002":
                     item["best_validation_macro_f1"] >= baseline_score + 0.002,
                     "fit_validation_accuracy_gap":
                     item["best_fit_eval_accuracy"] - item["best_validation_accuracy"]})
    table = pd.DataFrame(rows)
    if not table.empty:
        table.to_csv(RESULTS / "comparison_with_original.csv", index=False)
    if not args.candidate_id:
        if table.empty:
            return
        args.candidate_id = table.sort_values("best_validation_macro_f1", ascending=False).iloc[0].experiment_id

    original_logs = pd.read_csv(ROOT / "results/cnn_epoch_logs.csv")
    original_logs = original_logs.loc[
        original_logs.experiment_id.eq("cnn_grid_2") &
        original_logs.stage.eq("layer4_finetune")].sort_values("stage_epoch")
    candidate_logs = pd.read_csv(RESULTS / f"{args.candidate_id}_epochs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(original_logs.stage_epoch, original_logs.validation_macro_f1,
                 marker="o", label="Original baseline")
    axes[0].plot(candidate_logs.epoch, candidate_logs.validation_macro_f1,
                 marker="s", label=args.candidate_id)
    axes[0].set(xlabel="Fine-tuning epoch", ylabel="Validation macro-F1",
                title="Validation selection metric")
    axes[1].plot(original_logs.stage_epoch, original_logs.validation_accuracy,
                 marker="o", label="Original baseline")
    axes[1].plot(candidate_logs.epoch, candidate_logs.validation_accuracy,
                 marker="s", label=args.candidate_id)
    axes[1].set(xlabel="Fine-tuning epoch", ylabel="Validation accuracy",
                title="Validation accuracy")
    axes[2].plot(original_logs.stage_epoch, original_logs.validation_cross_entropy,
                 marker="o", label="Original baseline")
    axes[2].plot(candidate_logs.epoch, candidate_logs.validation_cross_entropy,
                 marker="s", label=args.candidate_id)
    axes[2].set(xlabel="Fine-tuning epoch", ylabel="Validation cross-entropy",
                title="Ordinary evaluation loss")
    for axis in axes:
        axis.legend()
    fig.tight_layout()
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / "original_vs_candidate_learning_curves.png", dpi=150)
    plt.close(fig)
    old_classes = pd.read_csv(ROOT / "results/cnn_grid_2_validation_per_class.csv", index_col=0)
    new_classes = pd.read_csv(
        RESULTS / f"{args.candidate_id}_validation_per_class.csv", index_col=0)
    class_comparison = pd.DataFrame({
        "class": LABELS,
        "original_precision": old_classes.loc[LABELS, "precision"].to_numpy(),
        "original_recall": old_classes.loc[LABELS, "recall"].to_numpy(),
        "original_f1": old_classes.loc[LABELS, "f1-score"].to_numpy(),
        "candidate_precision": new_classes.loc[LABELS, "precision"].to_numpy(),
        "candidate_recall": new_classes.loc[LABELS, "recall"].to_numpy(),
        "candidate_f1": new_classes.loc[LABELS, "f1-score"].to_numpy(),
    })
    class_comparison["f1_change"] = (
        class_comparison.candidate_f1 - class_comparison.original_f1)
    class_comparison.to_csv(RESULTS / "selected_class_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(class_comparison["class"], class_comparison.f1_change,
            color=["#187a55" if value >= 0 else "#b44a4a"
                   for value in class_comparison.f1_change])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Change in validation F1 vs original CNN",
           title=f"Per-class change: {args.candidate_id}")
    fig.tight_layout()
    fig.savefig(PLOTS / "selected_class_f1_change.png", dpi=150)
    plt.close(fig)
    print(table[["experiment_id", "best_epoch", "best_validation_accuracy",
                 "best_validation_macro_f1", "best_validation_cross_entropy",
                 "fit_validation_accuracy_gap", "delta_macro_f1_vs_original"]].to_string(index=False))


if __name__ == "__main__":
    main()
