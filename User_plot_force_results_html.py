"""Generate the upward and downward perturbation and training accuracy reports."""

from html import escape
from itertools import combinations
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import hex_to_rgb
from plotly.subplots import make_subplots
from scipy.stats import f_oneway, t

from User_analysis_brain_final_reports import (
    DATA_ROOT, export_plot_png, make_pairwise_comparison, read_workbook_snapshot,
)

import User_graph_settings as graphs
from User_graph_settings import GROUP_ORDER, pink_color, sine_color, white_color
from User_graph_settings import (
    asterisk_size_px, perturbation_asterisk_y_offset, pink_asterisk_size_px,
    sine_asterisk_size_px, training_asterisk_y_offset, training_asterisk_y_spacing,
    white_asterisk_size_px,
)

perturbation_html = True
force_output_accuracy_html = True
save_graphs_to_png = True

perturbation_show_datapoints = True
perturbation_show_ID = False
training_show_datapoints = False

RESULTS = DATA_ROOT.parent / "Results"
PNG_DIRECTORY = DATA_ROOT.parent / "Figures" / "Results"
PERTURBATION_SOURCE = "Perturbation_results_SD_factor_3_Asymptote_0.95.xlsx"
TRAINING_SOURCE = "Training_results.xlsx"
VARIABLE = "Normalized Average Spatial Error"
COLORS = {"Sine": sine_color, "Pink": pink_color, "White": white_color}


def load_results(source):
    with read_workbook_snapshot(RESULTS / source) as workbook:
        data = pd.read_excel(workbook, engine="openpyxl")
    if data["ID"].isna().any() or data["ID"].duplicated().any():
        raise ValueError(f"{source} requires a unique ID for every row.")
    unknown = set(data["Group"]) - set(GROUP_ORDER)
    if unknown:
        raise ValueError(f"Unknown groups in {source}: {unknown}")
    return data


def outline(group):
    return "#000000" if group == "White" else COLORS[group]


def tint(group, alpha):
    return f"rgba{(*hex_to_rgb(outline(group)), alpha)}"


def marker(group):
    return {"color": COLORS[group], "size": graphs.point_size,
            "line": {"color": outline(group), "width": graphs.point_outline_width}}


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def roster(data):
    entries = []
    for group in GROUP_ORDER:
        ids = data.loc[data["Group"] == group, "ID"].astype(str)
        ordered = sorted(ids, key=lambda identifier: int(identifier.rsplit("_", 1)[-1]))
        entries.append((group, len(ordered), ", ".join(ordered)))
    return table(("Group", "n", "Participant IDs"), entries)


def perturbation_data(data, direction):
    pre = pd.to_numeric(data[f"Median Pre {direction} Adaptation Time SD 3"], errors="coerce")
    post = pd.to_numeric(data[f"Median Post {direction} Adaptation Time SD 3"], errors="coerce")
    valid = np.isfinite(pre) & np.isfinite(post) & (pre > 0) & (post >= 0)
    result = data.loc[valid, ["ID", "Group"]].copy()
    result["Value"] = 100 * (pre[valid] - post[valid]) / pre[valid]
    return result.loc[np.isfinite(result["Value"])]


def asterisk_font(color):
    return {"color": color, "size": asterisk_size_px, "family": graphs.font_family}


def asterisk_svg(color, *, outlined=False):
    border = 'stroke="black" stroke-width="2" stroke-linejoin="round" paint-order="stroke fill"' if outlined else ""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">'
        '<text x="18" y="21" text-anchor="middle" dominant-baseline="central" '
        f'font-family="{escape(graphs.font_family, quote=True)}" font-size="30" '
        f'fill="{color}" {border}>*</text></svg>'
    )
    return "data:image/svg+xml," + quote(svg)


def add_perturbation_panel(figure, data, significant_pairs, column):
    for position, group in enumerate(GROUP_ORDER):
        rows = data.loc[data["Group"] == group]
        if rows.empty:
            continue
        figure.add_box(
            x=[position] * len(rows), y=rows["Value"], name=group,
            boxpoints="all" if perturbation_show_datapoints else False,
            jitter=0.28, pointpos=0, marker=marker(group), line={"color": outline(group)},
            fillcolor=COLORS[group] if group == "White" else tint(group, graphs.group_box_fill_opacity),
            text=rows["ID"] if perturbation_show_ID else None,
            hovertemplate=("%{text}<br>" if perturbation_show_ID else "") + "%{y:.2f}%<extra>" + group + "</extra>",
            showlegend=False,
            row=1, col=column)
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b", row=1, col=column, exclude_empty_subplots=False)
    figure.update_xaxes(title_text="Group", tickmode="array", tickvals=list(range(len(GROUP_ORDER))),
                        ticktext=GROUP_ORDER, range=[-0.5, len(GROUP_ORDER) - 0.5], row=1, col=column)
    figure.update_yaxes(title_text="Change in adaptation time (%)", row=1, col=column)
    if significant_pairs:
        low = min(0, data["Value"].min())
        high = max(0, data["Value"].max())
        gap = max(1, (high - low) * 0.075)
        offset = gap * 0.45 if perturbation_asterisk_y_offset is None else perturbation_asterisk_y_offset
        for level, (a, b) in enumerate(significant_pairs, start=1):
            y = high + gap * level
            a, b = GROUP_ORDER.index(a), GROUP_ORDER.index(b)
            foot = y - gap * 0.28
            for x0, x1, y0, y1 in ((a, b, y, y), (a, a, foot, y), (b, b, foot, y)):
                figure.add_shape(type="line", x0=x0, x1=x1, y0=y0, y1=y1,
                                 line={"color": "#000000", "width": 1.4}, row=1, col=column)
            figure.add_scatter(
                x=[(a + b) / 2], y=[y + offset], mode="text", text=["*"],
                textposition="middle center", textfont=asterisk_font("#000000"),
                showlegend=False, hoverinfo="skip", row=1, col=column,
            )
        top = high + gap * len(significant_pairs) + max(0, offset)
        headroom = max(gap, (top - low) * asterisk_size_px / 320)
        figure.update_yaxes(range=[low - gap, top + headroom], row=1, col=column)


def perturbation_figure(panels):
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Downward", "Upward"),
                           horizontal_spacing=0.15)
    for column, (data, significant_pairs) in enumerate(panels, start=1):
        add_perturbation_panel(figure, data, significant_pairs, column)
    figure.update_layout(**graphs.layout_style, height=graphs.perturbation_plot_height,
                         title={"text": "Change in Adaptation Time After Practice", "x": 0.5},
                         margin={"t": 78})
    figure.update_xaxes(**graphs.x_axis_style)
    figure.update_yaxes(**graphs.y_axis_style)
    figure.update_annotations(font_size=graphs.subplot_title_font_size)
    return figure


def perturbation_statistics(data):
    values = {group: data.loc[data["Group"] == group, "Value"].to_numpy() for group in GROUP_ORDER}
    stats = table(("Group", "n", "Mean (%)", "SD (%)"), [
        (group, len(x), f"{x.mean():.3f}" if len(x) else "—",
         f"{x.std(ddof=1):.3f}" if len(x) > 1 else "—") for group, x in values.items()
    ])
    if any(len(x) < 2 for x in values.values()) or all(np.ptp(x) == 0 for x in values.values()):
        return stats + "<h2>One-way ANOVA</h2><p>Insufficient within-group variation or sample size.</p>", []
    test = f_oneway(*values.values())
    df1 = len(values) - 1
    df2 = len(data) - len(values)
    eta = test.statistic * df1 / (test.statistic * df1 + df2)
    result = table(("Effect", "df1", "df2", "F", "p", "Partial η²"),
                   [("Group", df1, df2, f"{test.statistic:.3f}", f"{test.pvalue:.4g}", f"{eta:.3f}")])
    followups = ""
    significant = []
    if test.pvalue < 0.05:
        pairs = list(combinations(GROUP_ORDER, 2))
        rows = []
        for a, b in pairs:
            item = make_pairwise_comparison(a, b, values[a], values[b])
            p = item["p"]
            adjusted = min(1.0, len(pairs) * p) if p is not None else None
            if adjusted is not None and adjusted < 0.05:
                significant.append((a, b))
            rows.append((item["label"], f"{item['difference']:.3f}", display_p(p), display_p(adjusted)))
        followups = "<h2>Welch pairwise comparisons</h2>" + table(
            ("Comparison", "Mean difference", "p", "Bonferroni p"), rows,
        )
    return stats + "<h2>One-way ANOVA</h2>" + result + followups, significant


def display_p(value):
    return "—" if value is None else f"{value:.4g}"


def training_rows(data):
    columns = {f"{VARIABLE} Training {i}": i for i in range(1, 11)}
    long = data.melt(id_vars=["ID", "Group"], value_vars=list(columns), var_name="set", value_name="change")
    long["set"] = long["set"].map(columns)
    long["change"] = pd.to_numeric(long["change"], errors="coerce")
    return long.loc[np.isfinite(long["change"])].rename(columns={"ID": "participant", "Group": "group"})


def training_plot(data, significant_by_group):
    figure = go.Figure()
    for group in GROUP_ORDER:
        rows = data.loc[data["group"] == group]
        stats = rows.groupby("set")["change"].agg(["mean", "sem"]).reindex(range(1, 11))
        x = stats.index.tolist()
        lo = stats["mean"] - stats["sem"]
        hi = stats["mean"] + stats["sem"]
        figure.add_scatter(x=x, y=lo, mode="lines", line={"width": 0},
                           legendgroup=group, hoverinfo="skip", showlegend=False)
        figure.add_scatter(x=x, y=hi, mode="lines", fill="tonexty", fillcolor=tint(group, graphs.sem_opacity[group]),
                           line={"width": 0}, legendgroup=group, hoverinfo="skip", showlegend=False)
        if training_show_datapoints:
            figure.add_scatter(
                x=rows["set"], y=rows["change"], mode="markers", marker=marker(group),
                opacity=0.5, text=rows["participant"], legendgroup=group, showlegend=False,
                hovertemplate="%{text}<br>Set %{x}<br>%{y:.3f}% MVC<extra></extra>",
            )
        if group == "White":
            figure.add_scatter(x=x, y=stats["mean"], mode="lines", line={"color": outline(group), "width": 4},
                               legendgroup=group, hoverinfo="skip", showlegend=False)
        figure.add_scatter(
            x=x, y=stats["mean"], mode="lines+markers", name=group, legendgroup=group,
            line={"color": COLORS[group], "width": 2.2}, marker=marker(group),
            hovertemplate="Set %{x}<br>%{y:.3f}% MVC<extra>%{fullData.name}</extra>",
        )
    if any(significant_by_group.values()):
        bands = data.groupby(["group", "set"])["change"].agg(["mean", "sem"])
        upper = (bands["mean"] + bands["sem"].fillna(0)).groupby("set").max()
        lower = (bands["mean"] - bands["sem"].fillna(0)).min()
        if training_show_datapoints:
            upper = upper.combine(data.groupby("set")["change"].max(), max)
            lower = min(lower, data["change"].min())
        step = max(0.1, (upper.max() - lower) * 0.075)
        offset = step if training_asterisk_y_offset is None else training_asterisk_y_offset
        spacing = step if training_asterisk_y_spacing is None else training_asterisk_y_spacing
        levels = dict.fromkeys(upper.index, 0)
        marker_positions = []
        marker_images = []
        sizes = {"Sine": sine_asterisk_size_px, "Pink": pink_asterisk_size_px,
                 "White": white_asterisk_size_px}
        for group, sets in significant_by_group.items():
            if not sets:
                continue
            for number in sets:
                levels[number] += 1
            y = [upper[number] + offset + spacing * (levels[number] - 1) for number in sets]
            marker_positions.extend(y)
            hover = "Set %{x}<br>Helmert contrast: p < .05<extra>%{fullData.name}</extra>"
            size = asterisk_size_px if sizes[group] is None else sizes[group]
            marker_images.extend((group, number, value, size) for number, value in zip(sets, y, strict=True))
            figure.add_scatter(
                x=sets, y=y, mode="markers", marker={"size": size, "opacity": 0},
                name=group, legendgroup=group, showlegend=False, hovertemplate=hover,
            )
        top = max(upper.max(), max(marker_positions))
        bottom = min(lower, min(marker_positions)) - step
        largest_size = max(size for _, _, _, size in marker_images)
        headroom = max(step, (top - bottom) * largest_size / max(1, graphs.training_plot_height - 113))
        ceiling = top + headroom
        figure.update_yaxes(range=[bottom, ceiling])
        for group, number, y, size in marker_images:
            figure.add_layout_image(
                source=asterisk_svg(COLORS[group], outlined=group == "White"),
                xref="x", yref="y", x=number, y=y,
                sizex=max(0.65, 0.65 * size / 30),
                sizey=(ceiling - bottom) * 36 * (size / 30) / max(1, graphs.training_plot_height - 113),
                xanchor="center", yanchor="middle", sizing="contain", layer="above",
            )
    figure.update_xaxes(title_text="Training set", tickmode="linear", tick0=1, dtick=1)
    figure.update_yaxes(title_text="Normalized average spatial error (% MVC)")
    figure.update_layout(**graphs.layout_style, height=graphs.training_plot_height,
                         title={"text": "Force Tracking Accuracy Across Training", "x": 0.5},
                         margin={"t": 60})
    figure.update_xaxes(**graphs.x_axis_style)
    figure.update_yaxes(**graphs.y_axis_style)
    return figure


def helmert_statistics(data):
    """Test within-participant current-set minus later-set mean differences."""
    sets = list(range(1, 11))
    wide = data.pivot(index=["participant", "group"], columns="set", values="change")
    complete = wide.reindex(columns=sets).dropna()
    roster_data = complete.index.to_frame(index=False).rename(
        columns={"participant": "ID", "group": "Group"}
    )
    sections = []
    significant_by_group = {}
    for group in GROUP_ORDER:
        scores = complete.loc[complete.index.get_level_values("group") == group]
        n = len(scores)
        rows = []
        significant_sets = []
        unavailable = False
        for number in sets[:-1]:
            differences = scores[number] - scores.loc[:, number + 1:].mean(axis=1)
            mean = differences.mean() if n else None
            se = differences.sem() if n > 1 else np.nan
            statistic = p = None
            interval = "—"
            if np.isfinite(se) and se > 0:
                statistic = mean / se
                p = float(2 * t.sf(abs(statistic), n - 1))
                margin = float(t.isf(0.025, n - 1) * se)
                interval = f"[{mean - margin:.3f}, {mean + margin:.3f}]"
                if p < 0.05:
                    significant_sets.append(number)
            else:
                unavailable = True
            rows.append((
                f"Set {number} vs. mean of sets {number + 1}–10" if number < 9 else "Set 9 vs. Set 10",
                "—" if mean is None else f"{mean:.3f}", interval, max(n - 1, 0) if n > 1 else "—",
                display_p(statistic), display_p(p),
            ))
        significant_by_group[group] = significant_sets
        if significant_sets:
            last = significant_sets[-1]
            summary = f"Last detected difference from later sets: Set {last}."
        elif unavailable:
            summary = "No significant contrasts among those that could be tested."
        else:
            summary = "None of the nine contrasts had p < .05."
        sections.append(
            f"<h3>{escape(group)} (n = {n})</h3><p>{summary}</p>"
            + table(("Contrast", "Difference (% MVC)", "95% CI", "df",
                     "t", "p"), rows)
        )
    subject_means = complete.mean(axis=1)
    groups = subject_means.index.get_level_values("group")
    pairwise = []
    pairs = list(combinations(GROUP_ORDER, 2))
    for first, second in pairs:
        item = make_pairwise_comparison(
            first, second, subject_means[groups == first].to_numpy(),
            subject_means[groups == second].to_numpy(),
        )
        difference = item["difference"]
        p = item["p"]
        adjusted = min(1.0, len(pairs) * p) if p is not None else None
        pairwise.append((
            item["label"], item["n1"], item["n2"],
            "—" if difference is None else f"{difference:.3f}",
            display_p(p), display_p(adjusted),
        ))
    group_table = table(
        ("Comparison", "n first", "n second", "Difference (% MVC)", "Welch p", "Bonferroni p"),
        pairwise,
    )
    return (
        "<h2>Forward Helmert contrasts by group</h2>" + "".join(sections)
        + "<h2>Between-group comparisons averaged across sets</h2>" + group_table,
        roster_data, significant_by_group,
    )


def report_section(figure, statistics, participants, *, include_plotlyjs=True):
    chart = figure.to_html(full_html=False, include_plotlyjs=include_plotlyjs)
    return f"{chart}{statistics}<h2>Participants included in the analysis</h2>{roster(participants)}"


def write_report(filename, title, note, content):
    path = RESULTS / filename
    path.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
body {{ font: 16px system-ui, sans-serif; color: #172534; background: #f1f5f9; margin: 0; }}
main {{ max-width: 1140px; margin: 24px auto; padding: 22px; background: white; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
th, td {{ border-bottom: 1px solid #d5dee6; padding: 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
</style></head>
<body><main><h1>{escape(title)}</h1><p>{escape(note)}</p>
{content}
</main></body></html>""", encoding="utf-8")
    print(path)


def main():
    if perturbation_html:
        workbook = load_results(PERTURBATION_SOURCE)
        sections, panels = [], []
        for direction, title in (("Down", "Downward"), ("Up", "Upward")):
            data = perturbation_data(workbook, direction)
            statistics, significant_pairs = perturbation_statistics(data)
            panels.append((data, significant_pairs))
            sections.append(
                f"<section><h2>{title} perturbations</h2>{statistics}"
                f"<h3>Participants included in the analysis</h3>{roster(data)}</section>"
            )
        figure = perturbation_figure(panels)
        if save_graphs_to_png:
            export_plot_png(figure, PNG_DIRECTORY / "force_perturbation_percentage.png")
        chart = figure.to_html(full_html=False, include_plotlyjs=True)
        write_report(
            "force_perturbation_percentage_anova.html", "Perturbation adaptation",
            "Median adaptation times use the SD × 3 criterion. Improvement is 100 × (pre − post) / pre. "
            "Positive values indicate shorter adaptation times after practice. Each direction has its own one-way group ANOVA. "
            "For significant ANOVAs, Bonferroni adjusts the three pairwise group comparisons within that direction. An asterisk marks a pair with adjusted p < .05.",
            chart + "".join(sections),
        )
    if force_output_accuracy_html:
        data = training_rows(load_results(TRAINING_SOURCE))
        statistics, roster_data, significant_by_group = helmert_statistics(data)
        figure = training_plot(data, significant_by_group)
        if save_graphs_to_png:
            export_plot_png(figure, PNG_DIRECTORY / "force_training_normalized_spatial_error.png")
        write_report(
            "force_training_normalized_spatial_error_helmert.html", "Force output accuracy during training",
            "The plot shows mean normalized spatial error and SEM at each set. "
            "Forward Helmert contrasts compare each set with the mean of all later sets, "
            "using paired observations from participants with all ten sets within each group. "
            "Asterisks mark unadjusted Helmert p < .05 in the corresponding group color. Positive differences indicate larger error in the earlier set. "
            "Between-group comparisons use each participant’s mean across all ten sets, "
            "with two-sided Welch tests and Bonferroni adjustment across the three group pairs. "
            "The Helmert contrasts show where differences were detected. Establishing a plateau would require a prespecified equivalence margin.",
            report_section(figure, statistics, roster_data),
        )


if __name__ == "__main__":
    main()
