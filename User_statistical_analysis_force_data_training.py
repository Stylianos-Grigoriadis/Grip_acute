"""Normality of normalized mean spatial error within each signal and practice set."""
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats
from grip_sphericity import mauchly

results = next(Path.home().glob("OneDrive*/My Files/PhD/Projects/Grip training older adults/Results"))
workbook = results / "Force output" / "Training_results.xlsx"
output = results / "Statistical analysis Python" / "Training_statistics.html"
fills = {"Sine": "black", "Pink": "#B03D75", "White": "white"}
prefix = "Normalized Average Spatial Error Training "


def p_text(p):
    return "<0.001" if p < .001 else f"{p:.4f}"


def p_cell(p):
    value = escape(p_text(p))
    return f'<strong class="low-p">{value}</strong>' if p < .05 else value


def image(fig, label):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=130)
    encoded = b64encode(buffer.getvalue()).decode()
    return f'<img alt="{label}" src="data:image/png;base64,{encoded}">'


def signal_section(data, group):
    fill = fills[group]
    edge = "black" if group == "White" else fill
    boxes = Figure(figsize=(12, 4), layout="constrained")
    ax = boxes.subplots()
    qq = Figure(figsize=(12, 5), layout="constrained")
    panels = qq.subplots(2, 5).ravel()
    rng = np.random.default_rng(42)
    rows = []
    for number, panel in enumerate(panels, 1):
        scores = data.loc[data.Group == group, prefix + str(number)].dropna()
        w, p = stats.shapiro(scores)
        low, high = scores.quantile([.25, .75])
        margin = 1.5 * (high - low)
        flagged = scores[~scores.between(low - margin, high + margin)]
        rows.append([number, len(scores), scores.mean(), scores.std(), w, p,
                     ", ".join(sorted(flagged.index)) or "—"])

        ax.boxplot(scores, positions=[number], widths=.48, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=fill, edgecolor=edge),
                   medianprops=dict(color="black" if group == "White" else "white"))
        x = number + rng.uniform(-.13, .13, len(scores))
        ax.scatter(x, scores, s=22, facecolor=fill, edgecolor="black" if group == "White" else "white", linewidth=.7, zorder=3)
        for i, (participant, value) in enumerate(flagged.sort_values().items()):
            dx = -5 if i % 2 == 0 else 5
            ax.annotate(participant, (x[scores.index.get_loc(participant)], value),
                        xytext=(dx, 5), textcoords="offset points", fontsize=8,
                        ha="right" if dx < 0 else "left", color="#882d38")

        (theoretical, observed), (slope, intercept, _) = stats.probplot(scores)
        panel.plot(theoretical, intercept + slope * theoretical, lw=1, color="#888")
        panel.scatter(theoretical, observed, s=16, facecolor=fill, edgecolor=edge, linewidth=.7)
        panel.set_title(f"Set {number}   p {'' if p < .001 else '= '}{p_text(p)}", fontsize=10,
                        color="#b42330" if p < .05 else "#222")
        panel.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel="Practice set", ylabel="Mean spatial error (% MVC)", xticks=range(1, 11),
           xlim=(.35, 10.65))
    ax.margins(y=.16)
    ax.spines[["top", "right"]].set_visible(False)
    qq.supxlabel("Theoretical normal quantile")
    qq.supylabel("Mean spatial error (% MVC)")
    table = pd.DataFrame(rows, columns=["Set", "n", "Mean (% MVC)", "SD", "Shapiro W", "p", "Box-plot flags"])
    table["Box-plot flags"] = table["Box-plot flags"].map(escape)
    table["p"] = table["p"].map(p_cell)
    return (f'<section id="{group}"><h2>{group}</h2>'
            + image(boxes, group + " spatial error by practice set")
            + table.to_html(index=False, border=0, escape=False, float_format="{:.4f}".format)
            + '<details><summary>Normal Q–Q plots for all ten sets</summary>'
            + image(qq, group + " normal Q–Q plots") + '</details></section>')


def assumption_tables(data):
    scores = data[[prefix + str(i) for i in range(1, 11)]]
    tests = []
    for number, column in enumerate(scores, 1):
        samples = [scores.loc[data.Group == group, column].dropna() for group in fills]
        f, p = stats.levene(*samples, center="mean")
        tests.append([number, len(samples)-1, sum(map(len, samples))-len(samples), f, p])
    levene = pd.DataFrame(tests, columns=["Set", "df1", "df2", "F", "p"])

    # Pool within-group residuals, then project onto orthonormal set contrasts.
    complete = scores.dropna()
    groups = data.loc[complete.index, "Group"]
    sphericity = pd.DataFrame([mauchly(complete, groups)],
                              columns=["n", "Mauchly W", "Approx. χ²", "df", "p", "GG ε"])

    def render(table):
        table["p"] = table["p"].map(p_cell)
        return table.to_html(index=False, border=0, escape=False, float_format="{:.4f}".format)

    return ( '<section id="panel-sphericity" hidden><h2>Sphericity</h2>'
             '<p>Mauchly’s test across the ten sets applies to the Set and Signal × Set effects. '
             'GG ε is the Greenhouse–Geisser correction factor.</p>' + render(sphericity) + '</section>'
             '<section id="panel-levene" hidden><h2>Homogeneity of variances</h2>'
             '<p>Mean-centered Levene tests across signals within each set. Diagnostic p-values are unadjusted.</p>'
             + render(levene) + '</section>')


def graphs_section(groups, last_significant):
    from matplotlib.patches import Patch
    import matplotlib.patheffects as effects

    fig = Figure(figsize=(13, 5), layout="constrained")
    ax = fig.subplots()
    rng = np.random.default_rng(42)
    legend = []
    for (group, frame), offset in zip(groups.items(), [-.26, 0, .26]):
        fill = fills[group]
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
                star = ax.annotate("∗", (x, frame[k].max()), xytext=(0, 16),
                                   textcoords="offset points", ha="center", va="bottom",
                                   fontsize=23, fontweight="bold", color=fill, zorder=5)
                if group == "White":
                    star.set_path_effects([effects.withStroke(linewidth=2, foreground="black")])
        legend.append(Patch(facecolor=fill, edgecolor=edge, label=group))
    ax.set(xlabel="Practice set", ylabel="Mean spatial error (% MVC)",
           xticks=range(1, 11), xlim=(.45, 10.55))
    ax.margins(y=.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    caption = " · ".join(f"{g} set {k} (p {'' if p < .001 else '= '}{escape(p_text(p))})"
                         for g, (k, p) in last_significant.items())
    return ('<section id="panel-graphs" hidden><h2>Tracking error across practice sets</h2>'
            + image(fig, "Spatial error by signal and set. Last significant Helmert contrasts: " +
                    ", ".join(f"{g} set {k}" for g, (k, _) in last_significant.items()))
            + '<p>Each dot represents one participant. An asterisk marks the last set in each signal group '
              'whose spatial error differed from the mean of its later sets (unadjusted Helmert p &lt; 0.05).</p>'
            + f'<p>{caption}</p></section>')


def anova_section(data):
    scores = data[[prefix + str(i) for i in range(1, 11)]].dropna().copy()
    scores.columns = range(1, 11)
    groups = {g: scores.loc[data.loc[scores.index, "Group"] == g] for g in fills}
    tables, last_significant = mixed_anova_tables(groups, "% MVC")
    return ('<section id="panel-anova" hidden><h2>Mixed ANOVA</h2>' + tables + '</section>'
            + graphs_section(groups, last_significant))


def mixed_anova_tables(groups, unit):
    from itertools import combinations
    from User_analysis_brain_final_reports import mixed_anova

    sets = range(1, 11)
    participant_count = sum(len(frame) for frame in groups.values())
    records = [dict(participant=pid, group=g, set=k, change=value)
               for g, frame in groups.items() for k in frame
               for pid, value in frame[k].items()]
    model = mixed_anova(records, list(groups))
    effects = pd.DataFrame(model["effects"]).rename(columns={
        "name": "Effect", "f": "F", "eta": "Partial η²"})
    decision = effects.set_index("Effect")["p"]
    effects["Effect"] = effects["Effect"].str.replace("Group", "Signal")

    def format_table(table, p_column="p"):
        table = table.copy()
        table[p_column] = table[p_column].map(p_cell)
        if "Raw p" in table:
            table["Raw p"] = table["Raw p"].map(lambda p: escape(p_text(p)))
        return table.to_html(index=False, border=0, escape=False, float_format="{:.4f}".format)

    def pair_row(label, a, b, paired=False):
        test = stats.ttest_rel(a, b) if paired else stats.ttest_ind(a, b, equal_var=False)
        return [label, a.mean() - b.mean(), test.statistic, test.df, test.pvalue]

    def pair_table(rows):
        table = pd.DataFrame(rows, columns=["Comparison", f"Difference ({unit})", "t", "df", "Raw p"])
        table["Bonferroni p"] = (table["Raw p"] * len(rows)).clip(upper=1)
        return format_table(table, "Bonferroni p")

    parts = [f'<p>{participant_count} participants. Greenhouse–Geisser ε = {model["epsilon"]:.4f} '
             'for Set and Signal × Set. Red indicates a decision p-value below 0.05.</p>',
             format_table(effects[["Effect", "df1", "df2", "F", "p", "Partial η²"]])]
    if decision["Group"] < .05:
        rows = [pair_row(f"{g} − {h}", groups[g].mean(axis=1), groups[h].mean(axis=1))
                for g, h in combinations(groups, 2)]
        parts += ["<h3>Signal comparisons across all sets</h3><p>Two-sided Welch tests on participant means. "
                  "Bonferroni adjustment across three pairs.</p>", pair_table(rows)]
    last_significant = {}
    if decision["Set"] < .05:
        parts += ["<h3>Planned forward Helmert contrasts</h3><p>Each set minus the participant’s mean "
                  "over all subsequent sets. Two-sided tests use unadjusted p-values.</p>"]
        for g, frame in groups.items():
            rows = []
            for k in range(1, 10):
                diff = frame[k] - frame.loc[:, k+1:10].mean(axis=1)
                test = stats.ttest_1samp(diff, 0)
                if test.pvalue < .05:
                    last_significant[g] = (k, test.pvalue)
                rows.append([k, f"{k+1}–10" if k < 9 else "10", len(diff), diff.mean(),
                             test.statistic, int(test.df), test.pvalue])
            parts += [f"<h4>{g}</h4>", format_table(pd.DataFrame(rows, columns=[
                "Set", "Later sets", "n", f"Difference ({unit})", "t", "df", "p"]))]
    if decision["Group × Set"] < .05:
        rows = [pair_row(f"Set {k}, {g} − {h}", groups[g][k], groups[h][k])
                for k in sets for g, h in combinations(groups, 2)]
        rows += [pair_row(f"{g}, set {k} − set {j}", frame[k], frame[j], paired=True)
                 for g, frame in groups.items() for k, j in combinations(sets, 2)]
        parts += ["<h3>Interaction comparisons</h3><p>Welch tests compare signals within each set. "
                  "Paired tests compare sets within each signal. Bonferroni adjustment across all "
                  "165 comparisons.</p>", pair_table(rows)]
    else:
        parts.append("<p>The interaction did not meet the .05 criterion for follow-up comparisons.</p>")
    return "".join(parts), last_significant


def main():
    data = pd.read_excel(workbook).set_index("ID")
    sections = [signal_section(data, group) for group in fills]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Practice trials | Statistical analysis</title>
    <style>body{{max-width:1100px;margin:auto;padding:2vw;font:16px/1.5 system-ui,sans-serif;
    color:#222;background:#f4f6f7}}section{{padding:2%;margin:1em 0;background:white;overflow:auto}}
    img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
    td,th{{text-align:right;padding:.45em;border-bottom:1px solid #ddd}}th{{background:#edf2f2}}
    summary,a{{color:#106960;font-weight:600}}summary{{cursor:pointer;margin-top:1em}}
    html{{scrollbar-gutter:stable;overflow-anchor:none}}
    nav{{display:flex;gap:8px;flex-wrap:wrap}} nav button{{padding:8px 18px;border:1px solid #106960;
    color:#106960;background:white;border-radius:6px;font:inherit;font-weight:600;cursor:pointer}}
    nav button[aria-pressed="true"]{{background:#106960;color:white}}
    @media print{{nav{{display:none}} [hidden]{{display:block!important}}}}
    .low-p{{color:#b42330}}</style>
    <h1>Practice spatial error · Statistical analysis</h1>
    <p>{len(data)} participants · Mean absolute spatial error (% MVC)</p>
    <nav aria-label="Statistical analyses">
    <button type="button" aria-controls="panel-normality" aria-pressed="true">Normality</button>
    <button type="button" aria-controls="panel-sphericity" aria-pressed="false">Sphericity</button>
    <button type="button" aria-controls="panel-levene" aria-pressed="false">Levene</button>
    <button type="button" aria-controls="panel-anova" aria-pressed="false">ANOVA</button>
    <button type="button" aria-controls="panel-graphs" aria-pressed="false">Graphs</button></nav>
    <div id="panel-normality"><p>Each dot shows one participant’s mean absolute spatial error for one set,
    expressed as a percentage of MVC. Labels identify scores beyond the 1.5 × IQR fences.</p>
    <p>Shapiro–Wilk p-values are unadjusted diagnostics for each signal and set. All participants are retained.</p>
    {''.join(sections)}</div>{assumption_tables(data)}{anova_section(data)}<footer>Source workbook · {workbook.name}</footer>
    <script>
    const buttons = document.querySelectorAll('nav button');
    function showPanel(id) {{
      for (const button of buttons) {{
        const panel = document.getElementById(button.getAttribute('aria-controls'));
        panel.hidden = panel.id !== id;
        button.setAttribute('aria-pressed', String(!panel.hidden));
      }}
    }}
    for (const button of buttons) {{
      const id = button.getAttribute('aria-controls');
      button.onclick = () => showPanel(id);
      if (id === 'panel-' + location.hash.slice(1)) showPanel(id);
    }}
    </script></html>"""
    output.parent.mkdir(exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
