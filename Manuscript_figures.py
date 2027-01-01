"""Display the manuscript figures in Matplotlib. Run this file in PyCharm."""
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np
import pandas as pd
from scipy import stats

from User_analysis_brain_final_reports import mixed_anova
from User_statistical_analysis_brain_data import brain_exclusions, workbook as brain_workbook

results = next(Path.home().glob("OneDrive*/My Files/PhD/Projects/Grip training older adults/Results"))
force_folder = results / "Force output"
figure_folder = results.parent / "Figures" / "Results"
column_width_cm = 14.65  # Text width in Main Manuscript - Zotero.docx
fills_by_group = {"Sine": "black", "Pink": "#B03D75", "White": "white"}
condition_labels = {"Sine": "Blocked", "Pink": "Structured", "White": "Random"}
save_ = False  # True saves all three figures; False only displays them.
manuscript_fonts = {
    "font.family": "Times New Roman",
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "legend.title_fontsize": 14,
}


def plot_perturbations(directions):
    fig = plt.figure(figsize=(10, 4.7), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    fills = ["black", "#B03D75", "white"]
    rng = np.random.default_rng(42)
    for ax, (label, samples, significant) in zip(axes, directions):
        for i, (scores, fill) in enumerate(zip(samples, fills)):
            edge = "black" if fill == "white" else fill
            ax.boxplot(scores, positions=[i], widths=.6, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=fill, edgecolor=edge, linewidth=1.6),
                       medianprops=dict(color="black" if fill == "white" else "white", linewidth=2),
                       whiskerprops=dict(color=edge), capprops=dict(color=edge))
            jitter = rng.uniform(-.13, .13, size=len(scores))
            ax.scatter(i + jitter, scores, s=22, facecolor=fill,
                       edgecolor="black" if fill == "white" else "white", linewidth=.7, zorder=3)
        top = max(x.max() for x in samples)
        step = max(1, np.ptp(np.concatenate(samples)) * .07)
        for level, (i, j, adjusted_p) in enumerate(significant):
            height = top + (level + 1) * step
            ax.plot([i,i,j,j], [height-step*.35,height,height,height-step*.35], color="#222", lw=1.3)
            stars = "*" if label == "Downward" else (
                "***" if adjusted_p < .001 else "**" if adjusted_p < .01 else "*")
            ax.text((i+j)/2, height, stars, ha="center", va="bottom", fontsize=18)
            ax.update_datalim([(i, height + step)])
        ax.autoscale_view()
        ax.set(xticks=range(3), xticklabels=[condition_labels[g] for g in fills_by_group],
               title=f"{label} perturbations")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e5e5", lw=.65)
        ax.axhline(0, color="#888", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Improvement in adaptation time (%)")
    return fig


def plot_training(groups, last_significant):
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(13, 5), layout="constrained")
    ax = fig.subplots()
    rng = np.random.default_rng(42)
    legend = []
    for (group, frame), offset in zip(groups.items(), [-.26, 0, .26]):
        fill = fills_by_group[group]
        edge = "black" if group == "White" else fill
        positions = frame.columns.to_numpy(dtype=float) + offset
        ax.boxplot(frame.to_numpy(), positions=positions, widths=.21,
                   manage_ticks=False, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=fill, edgecolor=edge),
                   medianprops=dict(color="black" if group == "White" else "white"),
                   whiskerprops=dict(color=edge), capprops=dict(color=edge))
        for k, x in zip(frame.columns, positions):
            ax.scatter(x + rng.uniform(-.065, .065, len(frame)), frame[k], s=11,
                       facecolor=fill, edgecolor="black" if group == "White" else "white",
                       linewidth=.7 if group == "White" else .4, zorder=3)
            if group in last_significant and k == last_significant[group][0]:
                star = ax.text(x, 13, "*", ha="center", va="center", fontsize=25,
                               fontweight="bold", color=fill, zorder=5)
                if group == "White":
                    star.set_path_effects([effects.withStroke(linewidth=2, foreground="black")])
        legend.append(Patch(facecolor=fill, edgecolor=edge, label=condition_labels[group]))
    ax.set(xlabel="Practice set", ylabel="Mean spatial error (% MVC)",
           xticks=range(1, 11), xlim=(.45, 10.55))
    ax.margins(y=.16)
    if last_significant:
        ax.set_ylim(top=max(14, ax.get_ylim()[1]))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    return fig


def plot_brain():
    data = pd.read_excel(brain_workbook, sheet_name="Hemoglobin changes")
    data = data.loc[~data.participant.isin(brain_exclusions)]
    sets = np.arange(1, 11)
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, sharey="row",
                             layout="constrained")
    colors = {**fills_by_group, "White": "#777777"}
    for row, species in enumerate(("O₂Hb", "HHb", "HbT")):
        for col, side in enumerate(("Left", "Right")):
            ax = axes[row, col]
            outcome = data.loc[data.signal == f"{side} {species}"]
            profiles = outcome.pivot(index=["group", "participant"], columns="set", values="change")
            profiles = profiles.reindex(columns=sets).replace([np.inf, -np.inf], np.nan).dropna()
            for group, color in colors.items():
                values = profiles.loc[group]
                mean = values.mean().to_numpy()
                sd = values.std(ddof=1).to_numpy()
                ax.fill_between(sets, mean - sd, mean + sd, color=color, alpha=.12, linewidth=0)
                line, = ax.plot(sets, mean, color=fills_by_group[group], lw=2,
                                label=condition_labels[group])
                if group == "White":
                    line.set_path_effects([effects.withStroke(linewidth=4, foreground="black")])
            ax.set(xticks=sets, xlim=(1, 10))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=.65)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(f"{side} prefrontal region")
            if col == 0:
                ax.set_ylabel(f"Δ{species} (Artinis units)")
            if row == 2:
                ax.set_xlabel("Practice set")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False,
               title="Group mean ± 1 SD")
    return fig


def save_column_figure(fig, filename):
    screen_size = fig.get_size_inches().copy()
    # A common layout width keeps printed fonts consistent across figures.
    layout_width = 7.0
    layout_height = layout_width * screen_size[1] / screen_size[0]
    print_dpi = 600
    render_dpi = print_dpi * (column_width_cm / 2.54) / layout_width
    try:
        fig.set_size_inches(layout_width, layout_height, forward=False)
        fig.savefig(figure_folder / filename, dpi=render_dpi,
                    pil_kwargs={"dpi": (print_dpi, print_dpi)})
    finally:
        fig.set_size_inches(screen_size, forward=False)


def main(save_=False):
    plt.rcParams.update(manuscript_fonts)
    raw = pd.read_excel(force_folder / "Perturbation_results_SD_factor_3_Asymptote_0.95.xlsx")
    directions = []
    for direction in ("Down", "Up"):
        pre = raw[f"Median Pre {direction} Adaptation Time SD 3"]
        post = raw[f"Median Post {direction} Adaptation Time SD 3"]
        improvement = 100 * (pre - post) / pre
        samples = [improvement[raw.Group == group] for group in fills_by_group]
        significant = []
        if stats.f_oneway(*samples).pvalue < .05:
            for i, j in combinations(range(len(samples)), 2):
                p = stats.ttest_ind(samples[i], samples[j], equal_var=False).pvalue
                adjusted = min(1, 3 * p)
                if adjusted < .05:
                    significant.append((i, j, adjusted))
        directions.append((direction + "ward", samples, significant))
    perturbations = plot_perturbations(directions)

    training = pd.read_excel(force_folder / "Training_results.xlsx").set_index("ID")
    scores = training[[f"Normalized Average Spatial Error Training {k}" for k in range(1, 11)]].dropna()
    scores.columns = range(1, 11)
    groups = {g: scores.loc[training.loc[scores.index, "Group"] == g] for g in fills_by_group}
    records = [dict(participant=pid, group=g, set=k, change=value)
               for g, frame in groups.items() for k in frame for pid, value in frame[k].items()]
    model = mixed_anova(records, list(groups))
    set_effect = next(effect for effect in model["effects"] if effect["name"] == "Set")
    last_significant = {}
    if set_effect["p"] < .05:
        for group, frame in groups.items():
            for k in range(1, 10):
                delta = frame[k] - frame.loc[:, k+1:10].mean(axis=1)
                p = stats.ttest_1samp(delta, 0).pvalue
                if p < .05:
                    last_significant[group] = (k, p)
    practice = plot_training(groups, last_significant)
    brain = plot_brain()
    if save_:
        figure_folder.mkdir(parents=True, exist_ok=True)
        save_column_figure(perturbations, "Perturbations.png")
        save_column_figure(practice, "Practice.png")
        save_column_figure(brain, "Brain.png")
    plt.show()


if __name__ == "__main__":
    main(save_=save_)
