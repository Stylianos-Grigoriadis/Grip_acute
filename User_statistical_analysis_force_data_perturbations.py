"""Check assumptions for separate one-way ANOVAs of adaptation improvement."""
from base64 import b64encode
from html import escape
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

results = next(Path.home().glob("OneDrive*/My Files/PhD/Projects/Grip training older adults/Results"))
workbook = results / "Force output" / "Perturbation_results_SD_factor_3_Asymptote_0.95.xlsx"
output = results / "Statistical analysis Python" / "Perturbation_statistics.html"
colors = {"Sine": "#5596c8", "Pink": "#de80ad", "White": "#ced5dc"}


def graph_panel(directions):
    fig = Figure(figsize=(10, 4.7), layout="constrained")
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
            stars = "***" if adjusted_p < .001 else "**" if adjusted_p < .01 else "*"
            ax.text((i+j)/2, height, stars, ha="center", va="bottom", fontsize=15)
            ax.update_datalim([(i, height + step)])
        ax.autoscale_view()
        ax.set(xticks=range(3), xticklabels=list(colors), title=f"{label} perturbations")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e5e5", lw=.65)
        ax.axhline(0, color="#888", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Improvement in adaptation time (%)")
    image = BytesIO()
    fig.savefig(image, format="png", dpi=180)
    encoded = b64encode(image.getvalue()).decode()
    return f'<section><h2>Improvement by signal group</h2><img alt="Box plots with individual participant scores for downward and upward perturbations" src="data:image/png;base64,{encoded}"><p>Each dot represents one participant. Brackets show Bonferroni-adjusted pairwise comparisons. * p &lt; .05, ** p &lt; .01, *** p &lt; .001. Boxes span the interquartile range and the center line marks the median. Whiskers extend to observations within the 1.5 × IQR fences.</p></section>'


def plot_groups(data):
    """Show the individual scores, box plots and normal Q-Q plots."""
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    boxes, qq = fig.subplots(1, 2)
    for position, (group, color) in enumerate(colors.items(), 1):
        scores = data.loc[data.Group == group, "Improvement"]
        boxes.boxplot(scores, positions=[position], widths=.46, patch_artist=True,
                      showfliers=False, boxprops={"facecolor": color, "alpha": .65},
                      medianprops={"color": "#182f42", "linewidth": 2})
        boxes.scatter(position + np.linspace(-.12, .12, len(scores)), scores,
                      s=22, facecolor="white" if group == "White" else "#263f53",
                      edgecolor="black" if group == "White" else "#263f53", zorder=3)
        for participant, value in scores[data.loc[scores.index, "Flag"]].items():
            boxes.text(position + .18, value, participant, color="#b42038", va="center")

        # Standardize within each group so all three can share a reference line.
        z = (scores - scores.mean()) / scores.std()
        theoretical, observed = stats.probplot(z, fit=False)
        qq.scatter(theoretical, observed, label=group, facecolor="white" if group == "White" else color,
                   edgecolor="black" if group == "White" else "#32495b", lw=.7)

    boxes.set(xticks=[1, 2, 3], xticklabels=list(colors), ylabel="Improvement (%)",
              title="Individual scores by signal")
    boxes.axhline(0, color="#8595a3", ls=":", zorder=0)
    boxes.margins(y=.12)
    qq.plot([-2.4, 2.4], [-2.4, 2.4], ls="--", lw=1, color="#8595a3", zorder=0)
    qq.set(title="Normal Q-Q plot", xlabel="Theoretical normal quantile",
           ylabel="Standardized improvement")
    qq.legend(frameon=False)
    for ax in (boxes, qq):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    image = BytesIO()
    fig.savefig(image, format="png", dpi=145)
    return b64encode(image.getvalue()).decode()


def anova_report(data, samples, label, descriptives):
    f, p = stats.f_oneway(*samples)
    grand_mean = data.Improvement.mean()
    between = sum(len(x) * (x.mean() - grand_mean)**2 for x in samples)
    within = sum(((x - x.mean())**2).sum() for x in samples)
    total = between + within
    df1, df2 = len(samples) - 1, len(data) - len(samples)
    anova = pd.DataFrame([
        ["Signal", between, df1, between / df1, f, p, between / total],
        ["Within groups", within, df2, within / df2, None, None, None],
        ["Total", total, df1 + df2, None, None, None, None],
    ], columns=["Source", "SS", "df", "MS", "F", "p", "Partial η²"])
    posthoc = "<p>The omnibus p-value exceeded 0.05, so the planned post hoc procedure ended here.</p>"
    significant = []
    if p < .05:
        rows = []
        pairs = list(combinations(zip(colors, samples), 2))
        for (first, a), (second, b) in pairs:
            test = stats.ttest_ind(a, b, equal_var=False)
            adjusted_p = min(1, len(pairs) * test.pvalue)
            if adjusted_p < .05:
                significant.append((list(colors).index(first), list(colors).index(second), adjusted_p))
            ci = test.confidence_interval(confidence_level=1 - .05 / len(pairs))
            rows.append([first + " − " + second, a.mean() - b.mean(), ci.low, ci.high,
                         test.statistic, test.df, test.pvalue, adjusted_p])
        comparisons = pd.DataFrame(rows, columns=["Pair", "Difference (pp)", "CI low", "CI high",
                                                  "Welch t", "df", "Raw p", "Bonferroni p"])
        posthoc = ("<p>Two-sided Welch tests. Differences and simultaneous 95% Bonferroni intervals "
                   "are in percentage points. Adjustment covers the three pairs in this direction.</p>"
                   + comparisons.to_html(index=False, border=0, float_format="{:.4f}".format))
    return (f"<section><h2>{label} perturbations</h2><h3>Improvement by signal</h3>"
            + descriptives.to_html(index=False, border=0, float_format="{:.2f}".format)
            + "<h3>One-way ANOVA</h3>" + anova.to_html(index=False, border=0, na_rep="—", float_format="{:.4f}".format)
            + "<h3>Post hoc comparisons</h3>" + posthoc + "</section>"), significant


def direction_report(raw, direction):
    pre = raw[f"Median Pre {direction} Adaptation Time SD 3"]
    post = raw[f"Median Post {direction} Adaptation Time SD 3"]
    data = pd.DataFrame({"Group": raw.Group, "Pre (s)": pre, "Post (s)": post})
    data["Improvement"] = 100 * (pre - post) / pre
    data["Flag"] = False

    # Test normality within each group. Flag scores beyond the box plot whiskers.
    samples = []
    summary = []
    for group in colors:
        scores = data.loc[data.Group == group, "Improvement"]
        samples.append(scores)
        w, p = stats.shapiro(scores)
        q1, q3 = scores.quantile([.25, .75])
        margin = 1.5 * (q3 - q1)
        flagged = scores[~scores.between(q1 - margin, q3 + margin)]
        data.loc[flagged.index, "Flag"] = True
        summary.append([group, len(scores), scores.mean(), scores.std(), w, p,
                        ", ".join(flagged.index) or "None"])

    # One mean-centered Levene test across the three groups per direction.
    f, p = stats.levene(*samples, center="mean")
    table = pd.DataFrame(summary, columns=["Signal", "n", "Mean (%)", "SD", "Shapiro W",
                                           "Shapiro p", "Flagged IDs"])
    label = direction + "ward"
    levene = f"""
    <section><h2>{label} perturbations</h2>
    <p><b>Levene's test</b> &nbsp; F(2, {len(data)-3}) = {f:.3f} &nbsp; p = {p:.4f}</p>
    {table[["Signal", "n", "Mean (%)", "SD"]].to_html(index=False, border=0, float_format="{:.3f}".format)}
    </section>"""
    normality = f"""
    <section><h2>{label} perturbations</h2>
    {table.to_html(index=False, border=0, float_format="{:.4f}".format)}
    <img alt="{label} box plots and normal Q-Q plot" src="data:image/png;base64,{plot_groups(data)}">
    <details><summary>View individual scores ({len(data)} participants)</summary>
    {data.rename(columns={"Improvement":"Improvement (%)"}).to_html(border=0, float_format="{:.3f}".format)}
    </details></section>"""
    anova, significant = anova_report(data, samples, label, table[["Signal", "n", "Mean (%)", "SD"]])
    return levene, normality, anova, (label, samples, significant)


def main():
    raw = pd.read_excel(workbook).set_index("ID")
    if not raw.index.is_unique:
        raise ValueError("Each participant must have one row in the results workbook.")
    levene, normality, anova, directions = zip(*(direction_report(raw, direction) for direction in ["Down", "Up"]))
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Perturbation analysis</title>
    <style>
    body{{font:16px/1.5 'Segoe UI',sans-serif;color:#193449;background:#f1f5f8;
          max-width:1100px;margin:auto;padding:2vw}}
    section{{background:white;border-radius:12px;padding:2%;margin:24px 0;overflow:auto}}
    h2{{margin:0}} b,summary{{color:#106960}} summary{{cursor:pointer;font-weight:600}}
    table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
    th,td{{text-align:right;padding:8px;border-bottom:1px solid #dfe7ed}}
    th{{background:#edf4f6}} img{{width:100%;margin:20px 0}}
    html{{scrollbar-gutter:stable;overflow-anchor:none}}
    nav{{display:flex;gap:8px}} nav button{{padding:8px 18px;border:1px solid #106960;
    color:#106960;background:white;border-radius:6px;font:inherit;font-weight:600;cursor:pointer}}
    nav button[aria-pressed="true"]{{background:#106960;color:white}}
    @media print{{nav{{display:none}} [hidden]{{display:block!important}}}}
    </style>
    <h1>Adaptation time by signal group</h1>
    <p>One-way ANOVA · {len(raw)} participants · all groups included</p>
    <p>Improvement (%) = 100 × (pre − post) / pre, using the workbook's median adaptation
    times. Positive scores indicate faster adaptation. Each participant contributes one score per
    direction. Independence between participants depends on the study design.</p>
    <nav aria-label="Statistical analyses"><button type="button" aria-controls="panel-levene" aria-pressed="false">Levene</button>
    <button type="button" aria-controls="panel-normality" aria-pressed="false">Normality</button>
    <button type="button" aria-controls="panel-anova" aria-pressed="true">ANOVA</button>
    <button type="button" aria-controls="panel-graphs" aria-pressed="false">Graphs</button></nav>
    <div id="panel-levene" hidden><p>Mean-centered Levene tests compare variances across the three groups.</p>
    {''.join(levene)}</div>
    <div id="panel-normality" hidden><p>Shapiro–Wilk tests assess the improvement scores within each group.
    In the Q–Q plots, points near the diagonal are consistent with normality.
    Box plots label observations beyond the 1.5 × IQR fences.</p>
    {''.join(normality)}</div>
    <div id="panel-anova">{''.join(anova)}</div>
    <div id="panel-graphs" hidden>{graph_panel(directions)}</div>
    <footer>Source workbook · {escape(workbook.name)}</footer>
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
      button.onclick = () => showPanel(button.getAttribute('aria-controls'));
    }}
    if (location.hash === '#levene') showPanel('panel-levene');
    if (location.hash === '#normality') showPanel('panel-normality');
    if (location.hash === '#graphs') showPanel('panel-graphs');
    </script></html>"""
    output.parent.mkdir(exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
