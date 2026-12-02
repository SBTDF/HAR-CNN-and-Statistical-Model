"""Plot measured CNN learning curves and configuration comparisons."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cnn_model import CONFIGS, OUT, PLOTS, LABELS


def main():
    train_counts = pd.read_csv(OUT / "class_counts.csv").set_index("class_name")["count"].reindex(LABELS)
    test_counts = pd.read_csv(OUT / "test_annotation_counts.csv").set_index("class_name")["count"].reindex(LABELS)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].bar(LABELS, train_counts, color="#315f9b")
    axes[0].set(ylabel="Images", title="Original labeled training distribution")
    axes[1].bar(LABELS, test_counts, color="#bb6a3d")
    axes[1].set(ylabel="Images", title="Established model-assisted test annotation distribution")
    axes[1].tick_params(axis="x", labelrotation=50)
    fig.tight_layout()
    fig.savefig(PLOTS / "class_distributions.png", dpi=150)
    plt.close(fig)
    logs = pd.read_csv(OUT / "cnn_epoch_logs.csv")
    warm = logs.loc[logs.experiment_id.eq("cnn_warmup")].sort_values("stage_epoch")
    fine = logs.loc[logs.stage.eq("layer4_finetune")]
    first = fine.loc[fine.stage_epoch.eq(1)].sort_values("experiment_id")
    if not first.empty:
        first[["experiment_id", "head_lr", "backbone_lr", "weight_decay",
               "validation_accuracy", "validation_macro_f1", "validation_cross_entropy",
               "elapsed_seconds"]].to_csv(OUT / "cnn_first_epoch_comparison.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(first.experiment_id, first.validation_macro_f1, color="#315f9b")
        ax.set(ylabel="Validation macro-F1 after one fine-tuning epoch",
               title="CNN configurations at the same initial epoch budget")
        fig.tight_layout()
        fig.savefig(PLOTS / "cnn_first_epoch_comparison.png", dpi=150)
        plt.close(fig)
    third = fine.loc[fine.stage_epoch.eq(3)].sort_values("experiment_id")
    if not third.empty:
        third[["experiment_id", "head_lr", "backbone_lr", "weight_decay",
               "validation_accuracy", "validation_macro_f1", "validation_cross_entropy",
               "elapsed_seconds"]].to_csv(OUT / "cnn_third_epoch_comparison.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(third.experiment_id, third.validation_macro_f1, color="#bb6a3d")
        ax.set(ylabel="Validation macro-F1 after three fine-tuning epochs",
               title="CNN configurations at the same three-epoch budget")
        fig.tight_layout()
        fig.savefig(PLOTS / "cnn_third_epoch_comparison.png", dpi=150)
        plt.close(fig)
    config_rows = []
    for config in CONFIGS:
        block = fine.loc[fine.experiment_id.eq(config["experiment_id"])].sort_values("stage_epoch")
        if block.empty:
            continue
        best = block.sort_values(["validation_macro_f1", "validation_cross_entropy", "stage_epoch"],
                                 ascending=[False, True, True]).iloc[0]
        final = block.iloc[-1]
        config_rows.append({"experiment_id": config["experiment_id"],
                            "head_lr": config["head_lr"], "backbone_lr": config["backbone_lr"],
                            "weight_decay": config["weight_decay"],
                            "completed_epochs": len(block), "planned_epochs": config["planned_epochs"],
                            "best_epoch": int(best.stage_epoch),
                            "best_validation_macro_f1": best.validation_macro_f1,
                            "best_validation_accuracy": best.validation_accuracy,
                            "best_validation_cross_entropy": best.validation_cross_entropy,
                            "final_epoch": int(final.stage_epoch),
                            "final_validation_macro_f1": final.validation_macro_f1,
                            "final_validation_accuracy": final.validation_accuracy,
                            "final_validation_cross_entropy": final.validation_cross_entropy})
        joined = pd.concat([warm, block]).sort_values("cumulative_epoch")
        for tag, train_col, val_col, ylabel in [
            ("accuracy", "train_eval_accuracy", "validation_accuracy", "Accuracy"),
            ("cross_entropy", "train_eval_cross_entropy", "validation_cross_entropy", "Cross-entropy"),
            ("macro_f1", None, "validation_macro_f1", "Macro-F1")]:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            if train_col:
                ax.plot(joined.cumulative_epoch, joined[train_col], marker="o", label="Training evaluation")
            ax.plot(joined.cumulative_epoch, joined[val_col], marker="s", label="Validation")
            ax.axvline(3.5, color="gray", linestyle="--", label="Warm-up / fine-tuning boundary")
            ax.set(xlabel="Cumulative epoch", ylabel=ylabel,
                   title=f"{config['experiment_id']}: measured {tag}")
            ax.set_xticks(joined.cumulative_epoch)
            ax.legend()
            fig.tight_layout()
            fig.savefig(PLOTS / f"{config['experiment_id']}_{tag}.png", dpi=150)
            plt.close(fig)
    if config_rows:
        table = pd.DataFrame(config_rows)
        table.to_csv(OUT / "cnn_configuration_results.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = [f"{r.experiment_id}\n{r.completed_epochs}/15 epochs" for r in table.itertuples()]
        ax.bar(labels, table.best_validation_macro_f1, color="#315f9b")
        ax.set(ylabel="Best measured validation macro-F1",
               title="CNN configuration comparison (completed epochs only)")
        fig.tight_layout()
        fig.savefig(PLOTS / "cnn_configuration_comparison.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
