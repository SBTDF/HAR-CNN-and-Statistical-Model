"""Summarize matched-seed baseline versus candidate validation experiments."""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from har_data import ROOT

RESULTS = ROOT / "followup" / "results"
PLOTS = ROOT / "followup" / "plots"
SEEDS = (42, 43, 44)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-prefix", required=True,
                        help="For example mild_aug for mild_aug_42/43/44")
    args = parser.parse_args()
    records = []
    for seed in SEEDS:
        for family, name in [("baseline", f"baseline_seed_{seed}"),
                             ("candidate", f"{args.candidate_prefix}_{seed}")]:
            path = RESULTS / f"{name}_summary.json"
            if not path.exists():
                raise FileNotFoundError(path)
            item = json.loads(path.read_text())
            records.append({"family": family, "experiment_id": name, "seed": seed,
                            "best_epoch": item["best_epoch"],
                            "completed_epochs": item["completed_epochs"],
                            "fit_accuracy": item["best_fit_eval_accuracy"],
                            "validation_accuracy": item["best_validation_accuracy"],
                            "validation_macro_f1": item["best_validation_macro_f1"],
                            "validation_cross_entropy": item["best_validation_cross_entropy"],
                            "fit_validation_accuracy_gap": item["best_fit_eval_accuracy"]
                            - item["best_validation_accuracy"]})
    frame = pd.DataFrame(records).sort_values(["seed", "family"])
    frame.to_csv(RESULTS / "seed_repeats_individual.csv", index=False)
    summary = frame.groupby("family").agg(
        n=("seed", "count"),
        accuracy_mean=("validation_accuracy", "mean"),
        accuracy_std=("validation_accuracy", "std"),
        macro_f1_mean=("validation_macro_f1", "mean"),
        macro_f1_std=("validation_macro_f1", "std"),
        cross_entropy_mean=("validation_cross_entropy", "mean"),
        cross_entropy_std=("validation_cross_entropy", "std"),
        gap_mean=("fit_validation_accuracy_gap", "mean"),
        gap_std=("fit_validation_accuracy_gap", "std")).reset_index()
    summary.to_csv(RESULTS / "seed_repeats_summary.csv", index=False)
    wide = frame.pivot(index="seed", columns="family", values="validation_macro_f1")
    paired = pd.DataFrame({"seed": wide.index,
                           "baseline_macro_f1": wide.baseline.values,
                           "candidate_macro_f1": wide.candidate.values,
                           "candidate_minus_baseline": (wide.candidate - wide.baseline).values})
    paired.to_csv(RESULTS / "seed_repeats_paired_differences.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for row in paired.itertuples():
        ax.plot([0, 1], [row.baseline_macro_f1, row.candidate_macro_f1],
                marker="o", label=f"Seed {row.seed}")
    ax.set(xticks=[0, 1], xticklabels=["Original settings", args.candidate_prefix],
           ylabel="Best validation macro-F1", title="Matched-seed comparison")
    ax.legend()
    fig.tight_layout()
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / "matched_seed_comparison.png", dpi=150)
    plt.close(fig)
    print(frame.to_string(index=False))
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
