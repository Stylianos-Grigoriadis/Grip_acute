"""Generate the upward and downward perturbation and training accuracy reports."""

from html import escape
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import hex_to_rgb
from scipy.stats import f_oneway, t

from User_analysis_brain_final_reports import (
    DATA_ROOT, GROUP_ORDER, make_pairwise_comparison,
    pink_color, read_workbook_snapshot, sine_color, white_color,
)

perturbation_html = False
force_output_accuracy_html = True
perturbation_show_datapoints = False
perturbation_show_ID = False
training_show_datapoints = False

RESULTS = DATA_ROOT.parent / "Results"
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
    return {"color": COLORS[group], "size": 7, "line": {"color": outline(group), "width": 1}}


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


def perturbation_boxplot(data, significant_pairs):
    figure = go.Figure()
    for group in GROUP_ORDER:
        rows = data.loc[data["Group"] == group]
        if rows.empty:
            continue
        figure.add_box(
            x=[group] * len(rows), y=rows["Value"], name=group,
            boxpoints="all" if perturbation_show_datapoints else False,
            jitter=0.28, pointpos=0, marker=marker(group), line={"color": outline(group)},
            fillcolor=COLORS[group] if group == "White" else tint(group, 0.24),
            text=rows["ID"] if perturbation_show_ID else None,
            hovertemplate=("%{text}<br>" if perturbation_show_ID else "") + "%{y:.2f}%<extra>" + group + "</extra>",
        )
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b")
    figure.update_xaxes(title_text="Group", categoryorder="array", categoryarray=GROUP_ORDER)
    figure.update_yaxes(title_text="Change in adaptation time (%)")
    if significant_pairs:
        low = min(0, data["Value"].min())
        high = max(0, data["Value"].max())
        gap = max(1, (high - low) * 0.075)
        for level, (a, b) in enumerate(significant_pairs, start=1):
            y = high + gap * level
            foot = y - gap * 0.28
            for x0, x1, y0, y1 in ((a, b, y, y), (a, a, foot, y), (b, b, foot, y)):
                figure.add_shape(type="line", x0=x0, x1=x1, y0=y0, y1=y1,
                                 line={"color": "#000000", "width": 1.4})
            figure.add_annotation(
                x=(GROUP_ORDER.index(a) + GROUP_ORDER.index(b)) / 2, y=y + gap * 0.14,
                text="*", showarrow=False, yanchor="bottom", font={"color": "#000000", "size": 20},
            )
        figure.update_yaxes(range=[low - gap, high + gap * (len(significant_pairs) + 1.3)])
    figure.update_layout(template="plotly_white", height=395, margin={"t": 22})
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


def training_plot(data):
    figure = go.Figure()
    for group in GROUP_ORDER:
        rows = data.loc[data["group"] == group]
        stats = rows.groupby("set")["change"].agg(["mean", "sem"]).reindex(range(1, 11))
        x = stats.index.tolist()
        lo = stats["mean"] - stats["sem"]
        hi = stats["mean"] + stats["sem"]
        figure.add_scatter(x=x, y=lo, mode="lines", line={"width": 0},
                           legendgroup=group, hoverinfo="skip", showlegend=False)
        figure.add_scatter(x=x, y=hi, mode="lines", fill="tonexty", fillcolor=tint(group, 0.12),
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
    figure.update_xaxes(title_text="Training set", tickmode="linear", tick0=1, dtick=1)
    figure.update_yaxes(title_text="Normalized average spatial error (% MVC)")
    figure.update_layout(template="plotly_white", height=395, margin={"t": 22})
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
            statistic = p = adjusted = None
            interval = "—"
            if np.isfinite(se) and se > 0:
                statistic = mean / se
                p = float(2 * t.sf(abs(statistic), n - 1))
                adjusted = min(1.0, 9 * p)
                margin = float(t.isf(0.05 / 18, n - 1) * se)
                interval = f"[{mean - margin:.3f}, {mean + margin:.3f}]"
                if adjusted < 0.05:
                    significant_sets.append(number)
            else:
                unavailable = True
            rows.append((
                f"Set {number} vs. mean of sets {number + 1}–10" if number < 9 else "Set 9 vs. Set 10",
                "—" if mean is None else f"{mean:.3f}", interval, max(n - 1, 0) if n > 1 else "—",
                display_p(statistic), display_p(p), display_p(adjusted),
            ))
        if significant_sets:
            last = significant_sets[-1]
            summary = f"Last detected difference from later sets: Set {last}."
        elif unavailable:
            summary = "No significant contrasts among those that could be tested."
        else:
            summary = "None of the nine contrasts met the adjusted significance criterion."
        sections.append(
            f"<h3>{escape(group)} (n = {n})</h3><p>{summary}</p>"
            + table(("Contrast", "Difference (% MVC)", "Simultaneous 95% CI", "df",
                     "t", "p", "Bonferroni p"), rows)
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
        roster_data,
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
        sections = []
        for index, direction in enumerate(("Down", "Up")):
            data = perturbation_data(workbook, direction)
            statistics, significant_pairs = perturbation_statistics(data)
            content = report_section(
                perturbation_boxplot(data, significant_pairs), statistics, data,
                include_plotlyjs=index == 0,
            )
            direction_title = "Downward" if direction == "Down" else "Upward"
            sections.append(f"<section><h2>{direction_title} perturbations</h2>{content}</section>")
        write_report(
            "force_perturbation_percentage_anova.html", "Perturbation adaptation",
            "Median adaptation times use the SD × 3 criterion. Improvement is 100 × (pre − post) / pre. "
            "Positive values indicate shorter adaptation times after practice. Each direction has its own one-way group ANOVA. "
            "For significant ANOVAs, Bonferroni adjusts the three pairwise group comparisons within that direction. An asterisk marks a pair with adjusted p < .05.",
            "".join(sections),
        )
    if force_output_accuracy_html:
        data = training_rows(load_results(TRAINING_SOURCE))
        statistics, roster_data = helmert_statistics(data)
        write_report(
            "force_training_normalized_spatial_error_helmert.html", "Force output accuracy during training",
            "The plot shows mean normalized spatial error and SEM at each set. "
            "Forward Helmert contrasts compare each set with the mean of all later sets, "
            "using paired observations from participants with all ten sets within each group. "
            "Bonferroni adjusts the nine tests within each group. Positive differences indicate larger error in the earlier set. "
            "Between-group comparisons use each participant’s mean across all ten sets, "
            "with two-sided Welch tests and Bonferroni adjustment across the three group pairs. "
            "The Helmert contrasts show where differences were detected. Establishing a plateau would require a prespecified equivalence margin.",
            report_section(training_plot(data), statistics, roster_data),
        )


if __name__ == "__main__":
    main()
