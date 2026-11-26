"""Run the Concrete Strength and Auto MPG feature effects experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from iml_feature_effects.data import load_auto_mpg, load_concrete
from iml_feature_effects.study import FIT_LEVELS, StudyResult, run_study

FEATURE_LABELS = {
    "Age": ("Curing age (days)", "Change in strength (MPa)"),
    "weight": ("Vehicle weight (lb)", "Change in fuel economy (MPG)"),
}
FAMILY_LABELS = {"Tree": "Decision tree", "MLP": "Neural network (MLP)"}


def plot_effects(result: StudyResult, family: str, path: Path) -> None:
    """Make one figure with three fit levels and all three effect curves."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharex=True, sharey=True, layout="constrained")
    x_label, y_label = FEATURE_LABELS[result.feature]
    effects = result.effects[family]
    legend = [
        Line2D([], [], color="0.6", lw=1.2, label="Centered ICE"),
        Line2D([], [], color="#20658f", lw=2.2, label="Centered PDP"),
        Line2D([], [], color="#b55319", lw=2.0, ls="--", label="ALE at same reference"),
    ]

    for ax, level in zip(axes, FIT_LEVELS, strict=True):
        ax.set(xlabel=x_label, title=level)
        if level not in effects:
            ax.text(0.5, 0.5, "No qualifying model", ha="center", transform=ax.transAxes)
            continue
        effect = effects[level]
        ax.axhline(0, color="0.8", lw=0.8)
        ax.axvline(result.reference, color="0.8", lw=0.8, ls=":")
        ax.plot(result.grid, effect.ice[result.ice_rows].T, color="0.63", alpha=0.45, lw=0.8)
        ax.plot(result.grid, effect.pdp, color=legend[1].get_color(), lw=2.2)
        ax.plot(result.grid, effect.ale, color=legend[2].get_color(), lw=2.0, ls="--")
        ax.plot(result.heldout_values, np.full(len(result.heldout_values), 0.02), "|",
                transform=ax.get_xaxis_transform(), color="0.3", alpha=0.24, markersize=4)
        setting = f"Depth {effect.model}" if family == "Tree" else effect.model.replace("alpha=", "α = ")
        ax.set_title(f"{level} · {setting}\nValidation R² {effect.validation_r2:.3f} | Test R² {effect.test_r2:.3f}",
                     fontsize=9.5)
    axes[0].set_ylabel(y_label)
    fig.suptitle(f"{result.dataset} · {FAMILY_LABELS[family]}", fontsize=14)
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_results(results: list[StudyResult], output: Path) -> None:
    validation = pd.concat([result.validation for result in results], ignore_index=True)
    validation.to_csv(output / "validation_scores.csv", index=False)
    summaries, curves = [], []
    for result in results:
        for family, effects in result.effects.items():
            for level in FIT_LEVELS:
                if level not in effects:
                    continue
                effect = effects[level]
                scores = result.validation.loc[
                    (result.validation["family"] == family) & (result.validation["model"] == effect.model)
                ]
                identifiers = {"dataset": result.dataset, "family": family, "level": level, "model": effect.model}
                summaries.append({
                    **identifiers,
                    "mean_train_r2": scores["train_r2"].mean(),
                    "mean_validation_r2": effect.validation_r2,
                    "validation_r2_sd": scores["validation_r2"].std(),
                    "test_r2": effect.test_r2,
                    "mean_pdp_refit_sd": effect.stability,
                })
                curves.append(pd.DataFrame({
                    **identifiers,
                    "feature": result.feature,
                    "reference": result.reference,
                    "feature_value": result.grid,
                    "centered_pdp": effect.pdp,
                    "centered_ale": effect.ale,
                    "pdp_refit_sd": effect.refit_sd,
                }))
            missing = [level for level in FIT_LEVELS if level not in effects]
            if missing:
                print(f"{result.dataset}, {family}: no candidate met the criteria for {', '.join(missing)}")

    summary = pd.DataFrame(summaries, columns=[
        "dataset", "family", "level", "model", "mean_train_r2", "mean_validation_r2", "validation_r2_sd",
        "test_r2", "mean_pdp_refit_sd",
    ])
    summary.to_csv(output / "scores.csv", index=False)
    curve_data = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=[
        "dataset", "family", "level", "model", "feature", "reference", "feature_value", "centered_pdp",
        "centered_ale", "pdp_refit_sd",
    ])
    curve_data.to_csv(output / "curves.csv", index=False)
    print(summary.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    families = parser.add_mutually_exclusive_group()
    families.add_argument("--trees-only", dest="include_mlp", action="store_false", help="Skip the neural networks.")
    families.add_argument("--include-mlp", dest="include_mlp", action="store_true", help="Run both families (default).")
    parser.set_defaults(include_mlp=True)
    args = parser.parse_args()

    results = [
        run_study(dataset, feature, reference, seed=args.seed, repeats=args.repeats, include_mlp=args.include_mlp)
        for dataset, feature, reference in [
            (load_concrete(args.data_dir), "Age", 28.0),
            (load_auto_mpg(args.data_dir), "weight", None),
        ]
    ]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    save_results(results, args.results_dir)
    for result in results:
        name = result.dataset.lower().replace(" ", "_")
        for family in result.effects:
            plot_effects(result, family, args.results_dir / f"{name}_{family.lower()}.png")


if __name__ == "__main__":
    main()
