"""Normality of prefrontal hemoglobin changes by outcome, hemisphere, group and set."""
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats
from grip_sphericity import mauchly
from User_statistical_analysis_force_data_training import mixed_anova_tables

results = next(Path.home().glob("OneDrive*/My Files/PhD/Projects/Grip training older adults/Results"))
workbook = results / "Hemoglobins" / "hemoglobin_pre10s_trial0to30s_results.xlsx"
output = results / "Statistical analysis Python" / "Brain_statistics.html"
fills = {"Sine": "black", "Pink": "#B03D75", "White": "white"}
brain_exclusions = ["Pink_13", "Pink_5", "White_7", "Sine_10", "White_8", "Pink_4"]
red = "#b42330"


def plot_image(fig, label):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=115)
    encoded = b64encode(buffer.getvalue()).decode()
    return f'<img src="data:image/png;base64,{encoded}" alt="{escape(label)}">'


def group_report(frame, label, group, flag_counts):
    fill = fills[group]
    edge = "black" if group == "White" else fill
    boxes = Figure(figsize=(12, 3.4), layout="constrained")
    ax = boxes.subplots()
    qq = Figure(figsize=(12, 4.8), layout="constrained")
    rng = np.random.default_rng(42)
    rows = []
    for k, panel in enumerate(qq.subplots(2, 5).flat, 1):
        scores = frame.loc[(frame.group == group) & (frame.set == k)].set_index("participant").change
        scores = scores[np.isfinite(scores)]
        n = len(scores)
        w, p = stats.shapiro(scores) if n >= 3 and scores.nunique() > 1 else (np.nan, np.nan)
        p_label = ("<0.001" if p < .001 else f"{p:.4f}") if np.isfinite(p) else "Unavailable"
        p_html = escape(p_label)
        if p < .05:
            p_html = f'<strong class="low">{p_html}</strong>'
        low, high = scores.quantile([.25, .75])
        span = 1.5 * (high - low)
        flagged = scores[~scores.between(low - span, high + span)]
        if p < .05:
            for participant in flagged.index.unique():
                flag_counts[participant] += 1
        ids = escape(", ".join(flagged.index)) or "—"
        rows.append([k, n, scores.mean(), scores.std(), w, p_html, ids])

        panel.set_title(f"Set {k}   p {'= ' if p >= .001 else ''}{p_label}",
                        fontsize=9, color=red if p < .05 else "#222")
        panel.spines[["top", "right"]].set_visible(False)
        if n == 0:
            continue
        ax.boxplot(scores, positions=[k], widths=.46, manage_ticks=False, showfliers=False,
                   patch_artist=True, boxprops=dict(facecolor=fill, edgecolor=edge),
                   medianprops=dict(color="black" if group == "White" else "white"))
        x = k + rng.uniform(-.13, .13, n)
        ax.scatter(x, scores, s=18, color=fill, edgecolor="black" if group == "White" else "white",
                   lw=.65, zorder=3)
        for i, (pid, value) in enumerate(flagged.sort_values().items()):
            dx = 4 if i % 2 else -4
            ax.annotate(pid, (x[scores.index.get_loc(pid)], value), xytext=(dx, 3),
                        textcoords="offset points", ha="left" if dx > 0 else "right", fontsize=7, color=red)
        if n >= 2:
            (theory, ordered), (slope, intercept, _) = stats.probplot(scores)
            panel.plot(theory, intercept + slope * theory, color="#888", lw=.9)
            panel.scatter(theory, ordered, s=14, facecolor=fill, edgecolor=edge, lw=.65)

    ax.set(xlabel="Practice set", ylabel="Concentration change (Artinis units)",
           xticks=range(1, 11), xlim=(.35, 10.65))
    ax.margins(y=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.17)
    ax.set_axisbelow(True)
    qq.supxlabel("Theoretical normal quantile")
    qq.supylabel("Concentration change (Artinis units)")
    table = pd.DataFrame(rows, columns=["Set", "n", "Mean", "SD", "Shapiro W", "p", "Box-plot flags"])
    return (f'<section><h2>{label} · {group}</h2>'
            + plot_image(boxes, f"{label}, {group}, by practice set")
            + table.to_html(index=False, border=0, escape=False, float_format="{:.4f}".format, na_rep="—")
            + '<details><summary>Normal Q–Q plots for sets 1–10</summary>'
            + plot_image(qq, f"{label}, {group}, normal Q–Q plots") + '</details></section>')


def levene_table(frame, label):
    rows = []
    for k in range(1, 11):
        trial = frame.loc[(frame.set == k) & np.isfinite(frame.change)]
        samples = [trial.loc[trial.group == group, "change"] for group in fills]
        f, p = stats.levene(*samples, center="mean")
        value = "&lt;0.001" if p < .001 else f"{p:.4f}"
        if p < .05:
            value = f'<strong class="low">{value}</strong>'
        rows.append([k, *(s.std() for s in samples), len(samples)-1,
                     sum(map(len, samples))-len(samples), f, value])
    table = pd.DataFrame(rows, columns=["Set", *(g + " SD" for g in fills), "df1", "df2", "F", "p"])
    return f"<section><h2>{label}</h2>" + table.to_html(
        index=False, border=0, escape=False, float_format="{:.4f}".format) + "</section>"


def main():
    data = pd.read_excel(workbook, sheet_name="Hemoglobin changes")
    data = data.loc[~data.participant.isin(brain_exclusions)]
    sizes = data.groupby("group").participant.nunique()
    group_sizes = ", ".join(f"{group} {sizes[group]}" for group in fills)
    sections = []
    levene_sections = []
    sphericity_rows = []
    anova_sections = []
    flag_counts = dict.fromkeys(sorted(data.participant.unique()), 0)
    for species in ["O₂Hb", "HHb", "HbT"]:
        for side in ["Left", "Right"]:
            label = f"{side} {species}"
            frame = data.loc[data.signal == label]
            wide = frame.pivot(index=["group", "participant"], columns="set", values="change")
            complete = wide.reindex(columns=range(1, 11)).replace([np.inf, -np.inf], np.nan).dropna()
            groups = {group: complete.xs(group, level="group") for group in fills}
            tables, _ = mixed_anova_tables(groups, "Artinis units")
            anova_sections.append(f"<section><h2>{label}</h2>{tables}</section>")
            sphericity_rows.append([label, *mauchly(complete, complete.index.get_level_values("group"))])
            levene_sections.append(levene_table(frame, label))
            sections.extend(group_report(frame, label, group, flag_counts) for group in fills)

    counts = pd.Series(flag_counts, name="Count").sort_values(ascending=False, kind="stable")
    counts_table = counts.rename_axis("Participant ID").reset_index().to_html(index=False, border=0)
    sphericity = pd.DataFrame(sphericity_rows, columns=["Outcome", "n", "Mauchly W", "Approx. χ²", "df", "p", "GG ε"])
    def format_p(p):
        value = "&lt;0.001" if p < .001 else f"{p:.4f}"
        return f'<strong class="low">{value}</strong>' if p < .05 else value
    sphericity_table = sphericity.to_html(index=False, border=0, escape=False,
        formatters={"p": format_p, "Mauchly W": "{:.5g}".format}, float_format="{:.4f}".format)

    report = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Hemoglobin changes | Statistical analysis</title><style>
    html{scrollbar-gutter:stable;overflow-anchor:none}body{max-width:1100px;margin:auto;padding:2vw;
    font:16px/1.5 system-ui,sans-serif;background:#f4f6f7;color:#222}nav{display:flex;flex-wrap:wrap;gap:8px}
    button{padding:8px 18px;font:inherit;font-weight:600;background:white;color:#106960;border:1px solid #106960;
    border-radius:6px;cursor:pointer}button[aria-pressed=true]{background:#106960;color:white}
    section{background:white;padding:2%;margin:1em 0;overflow:auto}h2{margin:0}img{width:100%;height:auto}
    table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;
    padding:.45em;border-bottom:1px solid #ddd}th{background:#edf2f2}.low,.low-p{color:#b42330}
    summary{color:#106960;font-weight:600;cursor:pointer;margin-top:1em}
    @media print{nav{display:none}[hidden]{display:block!important}}</style>"""
    report += f"""<h1>Prefrontal hemoglobin changes</h1>
    <nav aria-label="Statistical analyses"><button type="button" aria-controls="panel-normality"
    aria-pressed="true">Normality</button>
    <button type="button" aria-controls="panel-levene" aria-pressed="false">Levene</button>
    <button type="button" aria-controls="panel-sphericity" aria-pressed="false">Sphericity</button>
    <button type="button" aria-controls="panel-anova" aria-pressed="false">ANOVA</button></nav>
    <p><b>{data.participant.nunique()} participants</b> ({group_sizes}). Additional exclusions for this brain analysis:
    {", ".join(brain_exclusions)}.</p>
    <div id="panel-normality"><p>Each dot is one participant’s average concentration during
    practice (0–30 s) minus the preceding 10-s baseline. Each Shapiro–Wilk test uses the available
    participant scores within one hemisphere, hemoglobin measure, signal group and set.</p>
    <p>Red p-values are below 0.05 (unadjusted). Box-plot labels identify observations beyond
    the 1.5 × IQR fences. Flagged observations are included in the tests.</p>
    {''.join(sections)}
    <section id="flag-counts"><h2>Box-plot flags in sets with Shapiro–Wilk p &lt; 0.05</h2>
    <p>Each count is one measure, side and practice set where the participant fell beyond the
    box-plot fences and the Shapiro–Wilk test for their signal group had p &lt; 0.05.</p>
    {counts_table}</section></div>
    <div id="panel-levene" hidden><p>Mean-centered Levene tests compare the variance of concentration
    changes across Sine, Pink and White within each set. Red indicates an unadjusted p-value below 0.05.</p>
    {''.join(levene_sections)}</div>
    <section id="panel-sphericity" hidden><h2>Sphericity across the ten practice sets</h2>
    <p>Each test uses participants with all ten sets for that outcome and pools residuals within
    signal groups. The Greenhouse–Geisser epsilon (GG ε) applies to the degrees of freedom for
    Set and Signal × Set. Red indicates an unadjusted Mauchly p-value below 0.05.</p>
    {sphericity_table}</section>
    <div id="panel-anova" hidden><p>Each model tests Signal (between participants), Set (within
    participants), and their interaction for one hemisphere and hemoglobin measure. Each uses
    participants with all ten sets. Follow-ups use the training analysis rules within each model.
    Omnibus p-values are unadjusted across the six models.</p>{''.join(anova_sections)}</div>
    <footer>Source workbook · {escape(workbook.name)}</footer>"""
    report += """<script>
    const buttons = document.querySelectorAll('nav button');
    function show(id) {
      for (const b of buttons) {
        const panel = document.getElementById(b.getAttribute('aria-controls'));
        panel.hidden = panel.id !== id;
        b.setAttribute('aria-pressed', String(!panel.hidden));
      }
    }
    for (const b of buttons) b.onclick = () => show(b.getAttribute('aria-controls'));
    if (location.hash === '#levene') show('panel-levene');
    if (location.hash === '#sphericity') show('panel-sphericity');
    if (location.hash === '#anova') show('panel-anova');
    </script></html>"""
    output.parent.mkdir(exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
