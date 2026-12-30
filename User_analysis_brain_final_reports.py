"""Generate the final per-participant fNIRS diagnostics and group ANOVA report."""

from functools import partial
from html import escape
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from plotly.colors import hex_to_rgb
from plotly.subplots import make_subplots
from scipy.stats import f
from scipy.stats import shapiro
from scipy.stats import ttest_ind
from scipy.stats import ttest_rel
import Lib_grip as lb
import numpy as np
import os
import pandas as pd
import plotly.graph_objects as go


import User_graph_settings as graphs
from User_graph_settings import GROUP_ORDER, pink_color, sine_color, white_color

# HTML output settings
create_participant_reports = False
create_group_results = True
save_results_excel = False  # True recalculates and refreshes the results workbook.
save_graphs_to_png = True


# Box plot settings
show_datapoints = False



# Paths, channel definitions, and analysis settings

BASELINE = ("10-second pretrial baseline", -10, 0, 30)
DATA_ROOT = Path(r"C:\Users\Administrator\OneDrive - Αριστοτέλειο Πανεπιστήμιο Θεσσαλονίκης\My Files\PhD\Projects\Grip training older adults\Data")
DATA_DIRECTORY = DATA_ROOT / "Valid Data"
OUTPUT_DIRECTORY = DATA_ROOT.parent / "Figures" / "New reports Hemoglobins"
PARTICIPANTS_FILE = DATA_ROOT / "Signals" / "Participants.xlsx"
SIDE_TRANSMITTERS = {"Left": (1, 2, 3), "Right": (4, 5, 6)}
SIGNALS = {
    f"{side} {name}": (side, species, transmitters)
    for side, transmitters in SIDE_TRANSMITTERS.items()
    for name, species in (("O₂Hb", ("O2Hb",)), ("HHb", ("HHb",)), ("HbT", ("O2Hb", "HHb")))
}
TSI_FIT_FACTOR_THRESHOLD = 90
CHANNEL_GROUPS = tuple(
    (side, species, transmitters)
    for side, transmitters in SIDE_TRANSMITTERS.items()
    for species in ("O2Hb", "HHb")
)
LONG_CHANNELS = {
    "Left Tx1 O2Hb": "[9322] Rx1 - Tx1  O2Hb",
    "Left Tx2 O2Hb": "[9322] Rx1 - Tx2  O2Hb",
    "Left Tx3 O2Hb": "[9322] Rx1 - Tx3  O2Hb",
    "Left Tx1 HHb": "[9322] Rx1 - Tx1  HHb",
    "Left Tx2 HHb": "[9322] Rx1 - Tx2  HHb",
    "Left Tx3 HHb": "[9322] Rx1 - Tx3  HHb",
    "Right Tx4 O2Hb": "[9323] Rx3 - Tx4  O2Hb",
    "Right Tx5 O2Hb": "[9323] Rx3 - Tx5  O2Hb",
    "Right Tx6 O2Hb": "[9323] Rx3 - Tx6  O2Hb",
    "Right Tx4 HHb": "[9323] Rx3 - Tx4  HHb",
    "Right Tx5 HHb": "[9323] Rx3 - Tx5  HHb",
    "Right Tx6 HHb": "[9323] Rx3 - Tx6  HHb"
}
SHORT_CHANNELS = {
    "Left Short Tx1 O2Hb": "[9322] Rx2 - Tx1  O2Hb",
    "Left Short Tx2 O2Hb": "[9322] Rx2 - Tx2  O2Hb",
    "Left Short Tx3 O2Hb": "[9322] Rx2 - Tx3  O2Hb",
    "Right Short Tx4 O2Hb": "[9323] Rx4 - Tx4  O2Hb",
    "Right Short Tx5 O2Hb": "[9323] Rx4 - Tx5  O2Hb",
    "Right Short Tx6 O2Hb": "[9323] Rx4 - Tx6  O2Hb",
    "Left Short Tx1 HHb": "[9322] Rx2 - Tx1  HHb",
    "Left Short Tx2 HHb": "[9322] Rx2 - Tx2  HHb",
    "Left Short Tx3 HHb": "[9322] Rx2 - Tx3  HHb",
    "Right Short Tx4 HHb": "[9323] Rx4 - Tx4  HHb",
    "Right Short Tx5 HHb": "[9323] Rx4 - Tx5  HHb",
    "Right Short Tx6 HHb": "[9323] Rx4 - Tx6  HHb"
}
TSI_SENSOR_GROUPS = {
    "Left": "[9322] Rx1 - Tx1,Tx2,Tx3",
    "Right": "[9323] Rx3 - Tx4,Tx5,Tx6",
}
TSI_FIT_FACTOR_CHANNELS = {
    side: f"{sensor}  TSI Fit Factor" for side, sensor in TSI_SENSOR_GROUPS.items()
}
MOTION_WINDOW_SECONDS = 2
MOTION_Z_THRESHOLD = 8
MOTION_CHANNELS = {**LONG_CHANNELS, **SHORT_CHANNELS}
BRAIN_FILTER_ORDER = 4
BRAIN_FILTER_PADDING_SECONDS = 60
BRAIN_FILTER_HIGH = 0.30
BRAIN_FILTER_LOW = 0.01
RESULTS_DIRECTORY = DATA_ROOT.parent / "Results" / "Hemoglobins"
PNG_DIRECTORY = DATA_ROOT.parent / "Figures" / "Results"
RESULTS_WORKBOOK = RESULTS_DIRECTORY / "hemoglobin_pre10s_trial0to30s_results.xlsx"
SUMMARY_NAME = "regressed_hemoglobin_pre10s_trial0to30s_anova.html"
UNITS = "Artinis concentration units"
PLOT_HZ = 10


# Recording intake and preprocessing

def iter_included_participant_folders(data_directory, participants):
    """Yield recording folders whose IDs are in the filtered workbook."""
    included_ids = set(participants["ID"].dropna().astype(str).str.strip())
    for participant_folder in sorted(Path(data_directory).iterdir()):
        if participant_folder.is_dir() and participant_folder.name in included_ids:
            yield participant_folder


def filter_hemoglobin_channels(data, fs):
    """Apply the existing band-pass to all hemoglobin channels."""
    return {
        column: lb.butter_bandpass_filtfilt_SOS(
            data[column].to_numpy(),
            fs,
            low=BRAIN_FILTER_LOW,
            high=BRAIN_FILTER_HIGH,
            order=BRAIN_FILTER_ORDER,
            plot=False,
            demean=False,
        )
        for column in [*LONG_CHANNELS.values(), *SHORT_CHANNELS.values()]
    }


def filter_hemoglobin_recording(data, fs, first_onset, last_window_end):
    """Filter continuous hemoglobin signals with the existing padding."""
    padding = round(BRAIN_FILTER_PADDING_SECONDS * fs)
    start = max(0, first_onset - padding)
    stop = min(data.height, last_window_end + padding + 1)
    segment = data.slice(start, stop - start)
    return start, filter_hemoglobin_channels(segment, fs)


def read_artinis_participant(participant_folder):
    """Read one Artinis recording with the existing event reader."""
    group, participant_number, *_ = participant_folder.name.split("_")
    brain_folder = participant_folder / "Brain data"
    artinis_name = f"Artinis_{group[0]}{participant_number}"

    recording = (
        lb.artinis_read_file_10_events_plot(
            str(brain_folder),
            artinis_name,
            write_manual_events_to_excel=False,
            plot=False,
        )
    )
    return group, recording


def detect_recording_motion(data, fs, *, window_seconds=MOTION_WINDOW_SECONDS, z_threshold=MOTION_Z_THRESHOLD):
    """Run the existing motion detector on each supplied hemoglobin channel."""
    motion = {}
    for label, column in MOTION_CHANNELS.items():
        samples = np.asarray(data[column])
        if np.isfinite(samples).all() and len(samples) > round(window_seconds * fs):
            mask, scores = lb.detect_motion_mask_from_movstd(
                time_window=window_seconds,
                signal=samples,
                fs=fs,
                thresh_z=z_threshold,
                plot=False,
            )
            motion[label] = (mask.astype(float), scores)
        else:
            motion[label] = (np.full(samples.shape, 2.0), np.full(samples.shape, np.nan))
    return motion


def read_participant_brain_sets(participant_folder, *, recording=None, include_motion=False):
    """Yield numbered fNIRS sets using the reader's event-specific boundaries."""
    if recording is None:
        recording = read_artinis_participant(participant_folder)
    group, (data, fs, event_indices, _, pre_indices, end_indices, _, _) = recording

    if include_motion and event_indices:
        motion = detect_recording_motion(data, fs)
        references = {}
        for channel, (mask, _) in motion.items():
            if not np.any(mask == 2):
                signal = data[MOTION_CHANNELS[channel]].to_numpy()
                moving_sd, _, _ = lb.moving_standard_deviation(signal, MOTION_WINDOW_SECONDS, fs)
                center = np.median(moving_sd)
                scale = 1.4826 * (np.median(np.abs(moving_sd - center)) + 1e-12)
                references[channel] = (float(center), float(scale))

    for set_number, (baseline_start, training_start, training_end) in enumerate(
        zip(pre_indices, event_indices, end_indices), start=1
    ):
        # Use the boundaries derived for this event, even if windows overlap.
        window_end = training_end
        set_data = data.slice(baseline_start, window_end - baseline_start + 1)
        time = set_data["Time"].to_numpy()
        training_start_in_set = training_start - baseline_start

        recording_set = {
            "Group": group,
            "Sampling Frequency": fs,
            "Raw Data": set_data,
            "Time From Training Start": time - time[training_start_in_set],
            "Training Start Index In Set": training_start_in_set,
            "Baseline Start Index": baseline_start,
            "Training Start Index": training_start,
            "Training End Index": training_end,
        }
        if include_motion:
            raw_window = slice(baseline_start, window_end + 1)
            recording_set["Motion Recording Reference"] = references
            recording_set["Motion"] = {
                channel: (mask[raw_window], scores[raw_window])
                for channel, (mask, scores) in motion.items()
            }
        yield set_number, recording_set


def read_workbook_snapshot(workbook_path):
    """Read the saved workbook with sharing enabled for Excel on Windows."""
    if os.name != "nt":
        return BytesIO(Path(workbook_path).read_bytes())

    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel32.CreateFileW
    open_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    open_file.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    generic_read = 0x80000000
    share_read_write_delete = 0x00000007
    open_existing = 3
    handle = open_file(
        os.fspath(workbook_path), generic_read, share_read_write_delete,
        None, open_existing, 0, None,
    )
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        close_handle(handle)
        raise
    with os.fdopen(descriptor, "rb") as workbook:
        return BytesIO(workbook.read())


def read_included_participants(participants_file):
    """Read participant metadata and remove rows marked Yes in Excluded?."""
    with read_workbook_snapshot(participants_file) as workbook:
        participants = pd.read_excel(workbook, engine="openpyxl")
    exclusion_status = participants["Excluded?"].astype("string").str.strip()
    excluded = exclusion_status.str.contains(r"^yes\b", case=False, na=False)
    return participants.loc[~excluded].copy()


# Per-set motion reference

def use_trial_reference(participant_sets, z_threshold=MOTION_Z_THRESHOLD):
    """Recenter and rescale the same moving SD using the displayed trial."""
    for set_data in participant_sets.values():
        recording_reference = set_data.pop("Motion Recording Reference")
        motion = set_data["Motion"]
        for channel, (recording_center, recording_scale) in recording_reference.items():
            _, scores = motion[channel]
            moving_sd = recording_center + recording_scale * scores
            center = np.median(moving_sd)
            scale = 1.4826 * (np.median(np.abs(moving_sd - center)) + 1e-12)
            trial_scores = (moving_sd - center) / scale
            motion[channel] = ((trial_scores > z_threshold).astype(float), trial_scores)


# Preparation of set windows

def filter_participant_sets(participant_sets, recording):
    """Filter the continuous recording and slice it at the existing set boundaries."""
    if not participant_sets:
        return
    _, (data, fs, event_indices, _, _, end_indices, _, _) = recording
    filter_start, filtered = filter_hemoglobin_recording(
        data, fs, event_indices[0], end_indices[-1]
    )
    for set_data in participant_sets.values():
        start = set_data["Baseline Start Index"] - filter_start
        stop = set_data["Training End Index"] - filter_start + 1
        set_data["Filtered Data"] = {
            channel: signal[start:stop] for channel, signal in filtered.items()
        }


def prepare_participant_sets(participant_folder, *, recording=None):
    """Prepare set windows, per-set motion masks, and filtered signals."""
    if recording is None:
        recording = read_artinis_participant(participant_folder)
    participant_sets = dict(read_participant_brain_sets(
        participant_folder, include_motion=True, recording=recording,
    ))
    use_trial_reference(participant_sets)
    filter_participant_sets(participant_sets, recording)
    return participant_sets


# Quality screening, descriptive statistics, and follow-up tests

def first_low_fit_factor(participant_sets):
    """Return the first set and side with a measured fit factor below the cutoff."""
    for set_number, set_data in participant_sets.items():
        raw = set_data["Raw Data"]
        for side, column in TSI_FIT_FACTOR_CHANNELS.items():
            samples = raw[column].to_numpy()
            low = samples[np.isfinite(samples) & (samples < TSI_FIT_FACTOR_THRESHOLD)]
            if low.size:
                return set_number, side, float(low.min())
    return None


def make_pairwise_comparison(first, second, a, b, *, paired=False):
    """Calculate a two-sided contrast between hemoglobin changes."""
    p_value = None
    if min(a.size, b.size) >= 2:
        if paired and np.ptp(a - b) > 0:
            p_value = ttest_rel(a, b).pvalue
        if not paired and (a.var(ddof=1) > 0 or b.var(ddof=1) > 0):
            p_value = ttest_ind(a, b, equal_var=False).pvalue
    return {
        "label": f"{first} − {second}",
        "n1": a.size,
        "n2": b.size,
        "difference": float(a.mean() - b.mean()) if a.size and b.size else None,
        "p": float(p_value) if p_value is not None and np.isfinite(p_value) else None,
        "holm": None,
    }


def followup_comparisons(rows, groups, anova):
    """Build follow-ups for effects whose reported decision p-value is below .05."""
    significant = set()
    for effect in anova["effects"]:
        p_value = effect["p"]
        if p_value is not None and p_value < 0.05:
            significant.add(effect["name"])

    if not significant:
        return {}

    by_group, _ = complete_set_scores(rows, groups)
    pairs = list(combinations(groups, 2))
    followups = {}
    if "Group" in significant:
        subject_means = {group: scores.mean(axis=1) for group, scores in by_group.items()}
        followups["Group · averaged across all sets"] = [
            make_pairwise_comparison(first, second, subject_means[first], subject_means[second])
            for first, second in pairs
        ]
    if "Set" in significant:
        pooled = np.concatenate(list(by_group.values()))
        followups["Set · comparisons across groups"] = [
            make_pairwise_comparison(
                f"Set {first + 1}", f"Set {second + 1}",
                pooled[:, first], pooled[:, second], paired=True,
            )
            for first, second in combinations(range(10), 2)
        ]
    if "Group × Set" in significant:
        followups["Group × Set · group comparisons within each set"] = [
            make_pairwise_comparison(
                f"Set {number + 1}, {first}", second,
                by_group[first][:, number], by_group[second][:, number],
            )
            for number in range(10) for first, second in pairs
        ]

    for comparisons in followups.values():
        tested = sorted(
            (item for item in comparisons if item["p"] is not None), key=lambda item: item["p"]
        )
        previous = 0.0
        for rank, item in enumerate(tested):
            previous = max(previous, min(1.0, (len(comparisons) - rank) * item["p"]))
            item["holm"] = previous
    return followups


def group_statistics(rows, groups):
    """Summarize usable participant changes by group and set."""
    summary = []
    for number in sorted({row["set"] for row in rows} | set(range(1, 11))):
        for group in groups:
            values = np.asarray([
                row["change"] for row in rows
                if row["set"] == number and row["group"] == group
                and row["change"] is not None and np.isfinite(row["change"])
            ])
            normality = shapiro(values) if values.size >= 3 and np.ptp(values) > 0 else None
            summary.append((
                number, group, len(values),
                float(values.mean()) if values.size else None,
                float(values.std(ddof=1)) if values.size >= 2 else None,
                float(normality.statistic) if normality is not None else None,
                float(normality.pvalue) if normality is not None else None,
            ))
    return summary


def format_group_tables(rows, groups, anova, *, units):
    """Render the group summary and any significant-effect follow-ups."""
    def format_value(value, spec):
        return "—" if value is None else format(value, spec)

    summary_rows = []
    for number, group, count, mean, sd, w, normality_p in group_statistics(rows, groups):
        summary_rows.append(
            f"<tr><td>{number}</td><td>{escape(group)}</td><td>{count}</td>"
            f"<td>{format_value(mean, '.3f')}</td><td>{format_value(sd, '.3f')}</td>"
            f"<td>{format_value(w, '.3f')}</td><td>{format_value(normality_p, '.4g')}</td></tr>"
        )

    tables = [
        "<h3>Group summary and normality by set</h3>"
        f"<p>Change and SD are in {escape(units)}. Counts include participants with usable values for the set.</p>"
        "<p>Shapiro–Wilk uses the participant change values within each group and set. "
        "P-values are unadjusted. A dash indicates fewer than three usable values or no variation.</p>"
        "<table><thead><tr><th>Set</th><th>Group</th><th>n</th><th>Mean change</th>"
        "<th>Sample SD</th><th>Shapiro–Wilk W</th><th>Shapiro–Wilk p</th></tr></thead><tbody>"
        + "".join(summary_rows) + "</tbody></table>"
    ]

    followups = followup_comparisons(rows, groups, anova)
    if not followups:
        tables.append("<p>No pairwise follow-ups met the omnibus p &lt; .05 criterion.</p>")
        return "".join(tables)

    tables.append(
        "<p>Follow-ups use the complete participants from the mixed ANOVA. The Set test uses its "
        "Greenhouse–Geisser p-value, as does the Group × Set test. "
        "Group comparisons use two-sided Welch tests. Set comparisons use paired t-tests. "
        "Holm adjustment is applied separately to each follow-up family below.</p>"
    )
    for title, comparisons in followups.items():
        pair_rows = []
        for item in comparisons:
            pair_rows.append(
                f"<tr><td>{escape(item['label'])}</td><td>{item['n1']}</td><td>{item['n2']}</td>"
                f"<td>{format_value(item['difference'], '.3f')}</td>"
                f"<td>{format_value(item['p'], '.4g')}</td>"
                f"<td>{format_value(item['holm'], '.4g')}</td></tr>"
            )
        tables.append(
            f"<h3>{title}</h3>"
            "<table><thead><tr><th>Comparison</th><th>n first</th><th>n second</th>"
            f"<th>Mean difference ({escape(units)})</th><th>p</th><th>Holm p</th></tr></thead><tbody>"
            + "".join(pair_rows) + "</tbody></table>"
        )
    return "".join(tables)


# Per-set regression and participant diagnostics

def fit_matched_channel(set_data, side, tx, species, baseline_start, split, stop):
    """Fit the task and matched short channel jointly and subtract only the short contribution."""
    long_label = f"{side} Tx{tx} {species}"
    short_label = f"{side} Short Tx{tx} {species}"
    filtered = set_data["Filtered Data"]
    long = filtered[LONG_CHANNELS[long_label]]
    short = filtered[SHORT_CHANNELS[short_label]]
    fs = set_data["Sampling Frequency"]
    relative_idx = np.arange(len(long)) - set_data["Training Start Index In Set"]
    baseline = (relative_idx >= round(baseline_start * fs)) & (relative_idx < round(split * fs))
    comparison = (relative_idx >= round(split * fs)) & (relative_idx < round(stop * fs))
    clean = np.isfinite(long) & np.isfinite(short)
    for label in (long_label, short_label):
        clean &= set_data["Motion"][label][0] == 0
    n_baseline = int(np.count_nonzero(clean & baseline))
    n_comparison = int(np.count_nonzero(clean & comparison))
    result = dict(long=long, short=short, adjusted=None, beta_task=None, beta_short=None,
                  before=None, after=None, n_baseline=n_baseline, n_comparison=n_comparison)
    if min(n_baseline, n_comparison) < 2:
        return result

    used = clean & (baseline | comparison)
    centered_short = short - short[clean & baseline].mean()
    design = np.column_stack((np.ones(used.sum()), comparison[used], centered_short[used]))
    beta, _, rank, _ = np.linalg.lstsq(design, long[used], rcond=None)
    if rank != design.shape[1]:
        return result
    adjusted = long - beta[2] * centered_short
    result.update(
        adjusted=adjusted,
        beta_task=float(beta[1]),
        beta_short=float(beta[2]),
        before=float(long[clean & comparison].mean() - long[clean & baseline].mean()),
        after=float(adjusted[clean & comparison].mean() - adjusted[clean & baseline].mean()),
    )
    return result


def plot_set_regression(set_data, baseline_start, split, stop):
    """Show the twelve matched channel pairs and their estimated contrasts."""
    titles = [
        f"{side} Tx{tx} {species.replace('O2Hb', 'O₂Hb')}"
        for side, species, transmitters in CHANNEL_GROUPS for tx in transmitters
    ]
    figure = make_subplots(
        rows=4, cols=3, subplot_titles=titles,
        specs=[[{"secondary_y": True} for _ in range(3)] for _ in range(4)],
        shared_xaxes="all",
        vertical_spacing=0.07,
        horizontal_spacing=0.07,
    )
    time = set_data["Time From Training Start"]
    stride = max(1, round(set_data["Sampling Frequency"] / PLOT_HZ))
    sample = np.unique(np.r_[np.arange(0, len(time), stride), len(time) - 1])
    table_rows = []
    shown = set()
    for row, (side, species, transmitters) in enumerate(CHANNEL_GROUPS, start=1):
        for col, tx in enumerate(transmitters, start=1):
            fit = fit_matched_channel(set_data, side, tx, species, baseline_start, split, stop)
            for key, name, color, short_axis in (
                ("long", "Long before regression", "#2563eb", False),
                ("short", "Matched short channel", "#b45309", True),
                ("adjusted", "Long after regression", "#16803c", False),
            ):
                if fit[key] is None:
                    continue
                figure.add_trace(go.Scatter(
                    x=time[sample], y=fit[key][sample], mode="lines", name=name,
                    legendgroup=key, showlegend=key not in shown,
                    line={"color": color, "width": 2 if key == "adjusted" else 1.5},
                    hovertemplate="%{fullData.name}<br>%{x:.2f} s<br>%{y:.4g}<extra></extra>",
                ), row=row, col=col, secondary_y=short_axis)
                shown.add(key)
            values = [fit[key] for key in ("before", "after", "beta_short", "beta_task")]
            cells = "".join(f"<td>{value:.4g}</td>" if value is not None else "<td>—</td>" for value in values)
            table_rows.append(
                f"<tr><td>{side} Tx{tx} {species.replace('O2Hb', 'O₂Hb')}</td>"
                f"<td>{fit['n_baseline']}</td><td>{fit['n_comparison']}</td>{cells}</tr>"
            )

    figure.add_vrect(x0=baseline_start, x1=split, fillcolor="#94a3b8", opacity=0.2, line_width=0, layer="below")
    figure.add_vline(x=split, line_dash="dash", line_color="#64748b")
    figure.update_xaxes(range=[-10, stop])
    figure.update_xaxes(title_text="Seconds from training onset", row=4)
    figure.update_layout(**graphs.layout_style, height=graphs.hemoglobin_participant_plot_height,
                         legend={"orientation": "h", "y": 1.07})
    figure.update_xaxes(**graphs.x_axis_style)
    figure.update_yaxes(**graphs.y_axis_style)
    figure.update_annotations(font_size=graphs.subplot_title_font_size)
    table = (
        "<table><thead><tr><th>Channel</th><th>Baseline samples</th><th>Comparison samples</th>"
        "<th>Long change before</th><th>Long change after</th><th>Short coefficient</th>"
        "<th>Task coefficient</th></tr></thead><tbody>" + "".join(table_rows) + "</tbody></table>"
    )
    return figure, table


def write_regression_report(participant_id, sets, output_directory):
    """Save the per-set diagnostics for the analysis baseline."""
    title = f"{escape(participant_id)} · Matched short-channel regression"
    label, baseline_start, split, stop = BASELINE
    charts = []
    for index, (number, set_data) in enumerate(sets.items()):
        plot, table = plot_set_regression(set_data, baseline_start, split, stop)
        chart = plot.to_html(full_html=False, include_plotlyjs=index == 0)
        charts.append(f"<article><h2>Set {number}</h2>{chart}{table}</article>")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font:16px system-ui,sans-serif; color:#172534; max-width:1440px; margin:auto; padding:24px; }}
article {{ border-top:1px solid #d5dee6; margin-top:28px; }}
table {{ border-collapse:collapse; width:100%; }}
th,td {{ text-align:right; padding:6px; border-bottom:1px solid #d5dee6; }}
th:first-child,td:first-child {{ text-align:left; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p>1. Filter both continuous traces at {BRAIN_FILTER_LOW:.2f}–{BRAIN_FILTER_HIGH:.2f} Hz.
2. Fit the long trace to an intercept, task term (0 in shaded baseline, 1 in comparison)
and the matched short trace centered on its usable baseline mean.
3. Subtract the fitted short contribution from the long trace.</p>
<p>The long traces share the left axis. The short trace uses the right axis.
Motion flags on either matched channel exclude samples from the fit and the table averages.
The plot still shows the recorded filtered traces and the fitted adjustment at their original
times. A dash indicates insufficient usable samples or a model that could not separate the terms.
The curves are thinned for display only.</p>
<p>{label}</p>
{"".join(charts)}
</body>
</html>
"""
    report_path = output_directory / f"{participant_id}_hemoglobin_regression.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


# Regional hemoglobin change

def calculate_change(set_data, corrected, side, species, transmitters, start, split, stop, *, task_start=None):
    """Subtract the baseline mean from the selected task mean across clean channels."""
    keys = [(side, tx, name) for tx in transmitters for name in species]
    if any(corrected[key] is None for key in keys):
        return {"change": None, "baseline_samples": 0, "training_samples": 0}

    signals = np.stack([
        np.sum([corrected[side, tx, name] for name in species], axis=0)
        for tx in transmitters
    ])
    clean = np.all(np.isfinite(signals), axis=0)
    for channel_side, tx, name in keys:
        for designation in ("", "Short "):
            label = f"{channel_side} {designation}Tx{tx} {name}"
            clean &= set_data["Motion"][label][0] == 0

    fs = set_data["Sampling Frequency"]
    relative = np.arange(signals.shape[1]) - set_data["Training Start Index In Set"]
    first, boundary, last = (round(time * fs) for time in (start, split, stop))
    task_first = boundary if task_start is None else round(task_start * fs)
    baseline = clean & (relative >= first) & (relative < boundary)
    training = clean & (relative >= task_first) & (relative < last)
    change = None
    if baseline.any() and training.any():
        baseline_mean = signals[:, baseline].mean(axis=0).mean()
        training_mean = signals[:, training].mean(axis=0).mean()
        change = float(training_mean - baseline_mean)
    return {
        "change": change,
        "baseline_samples": int(baseline.sum()),
        "training_samples": int(training.sum()),
    }


# Group box plots and mixed ANOVA

def format_anova_table(result):
    """Render the ANOVA and the number of participants included in it."""
    from html import escape

    counts = ", ".join(f"{escape(group)} {n}" for group, n in result["counts"].items())
    sample_note = f"<p>Complete participants by group: {counts or 'none'}. Excluded for missing sets: {result['excluded']}.</p>"
    if not result["effects"]:
        return sample_note + "<p>Mixed ANOVA unavailable. Three groups with complete participants are required.</p>"

    def display(value, spec):
        return "—" if value is None else format(value, spec)

    epsilon = display(result["epsilon"], ".3f")
    effect_rows = []
    for effect in result["effects"]:
        cells = [
            effect["name"], display(effect["df1"], ".2f"), display(effect["df2"], ".2f"),
            display(effect["f"], ".3f"), display(effect["p"], ".4g"),
            display(effect["eta"], ".3f"),
        ]
        effect_rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return (
        sample_note + f"<p>Greenhouse–Geisser ε = {epsilon}.</p>"
        "<table><thead><tr><th>Effect</th><th>df 1</th><th>df 2</th><th>F</th>"
        "<th>p</th><th>Partial η²</th></tr></thead><tbody>"
        + "".join(effect_rows) + "</tbody></table>"
    )


def complete_set_scores(rows, groups):
    """Collect matched set scores for each complete participant."""
    sets = range(1, 11)
    participants = {}
    for row in rows:
        values = participants.setdefault((row["group"], row["participant"]), {})
        values[row["set"]] = row["change"]

    complete_by_group = {group: [] for group in groups}
    for (group, _), values in participants.items():
        scores = [values.get(number) for number in sets]
        if all(value is not None and np.isfinite(value) for value in scores):
            complete_by_group[group].append(scores)

    arrays = {group: np.asarray(values).reshape(-1, 10) for group, values in complete_by_group.items()}
    return arrays, len(participants)


def mixed_anova(rows, groups):
    """Compute a split-plot ANOVA for complete participants in sets 1–10."""
    complete_by_group, participant_count = complete_set_scores(rows, groups)
    sets = range(1, 11)
    counts = {group: len(values) for group, values in complete_by_group.items()}
    n = sum(counts.values())
    g = len(groups)
    k = len(sets)
    result = {"counts": counts, "excluded": participant_count - n, "effects": []}
    if g != 3 or min(counts.values()) == 0 or n <= g:
        return result

    arrays = [np.asarray(complete_by_group[group]) for group in groups]
    all_scores = np.concatenate(arrays)
    grand_mean = all_scores.mean()
    set_means = all_scores.mean(axis=0)
    ss_group = ss_subject = ss_interaction = 0.0
    residual_blocks = []
    for scores in arrays:
        group_mean = scores.mean()
        participant_means = scores.mean(axis=1, keepdims=True)
        group_set_means = scores.mean(axis=0)
        ss_group += k * len(scores) * (group_mean - grand_mean) ** 2
        ss_subject += k * np.sum((participant_means - group_mean) ** 2)
        ss_interaction += len(scores) * np.sum(
            (group_set_means - group_mean - set_means + grand_mean) ** 2
        )
        residual_blocks.append(scores - participant_means - group_set_means + group_mean)

    ss_set = n * np.sum((set_means - grand_mean) ** 2)
    residuals = np.concatenate(residual_blocks)
    ss_error = np.sum(residuals ** 2)
    covariance = residuals.T @ residuals / (n - g)
    squared_trace = np.sum(covariance ** 2)
    epsilon = (
        float(np.clip(np.trace(covariance) ** 2 / ((k - 1) * squared_trace), 1 / (k - 1), 1))
        if squared_trace > 0 else None
    )
    result["epsilon"] = epsilon

    for name, effect_ss, error_ss, df1, df2, correction in (
        ("Group", ss_group, ss_subject, g - 1, n - g, 1),
        ("Set", ss_set, ss_error, k - 1, (n - g) * (k - 1), epsilon),
        ("Group × Set", ss_interaction, ss_error, (g - 1) * (k - 1), (n - g) * (k - 1), epsilon),
    ):
        statistic = float((effect_ss / df1) / (error_ss / df2)) if error_ss > 0 else None
        corrected_df1 = df1 * correction if correction is not None else None
        corrected_df2 = df2 * correction if correction is not None else None
        p_value = (
            float(f.sf(statistic, corrected_df1, corrected_df2))
            if statistic is not None and correction is not None else None
        )
        total_ss = effect_ss + error_ss
        result["effects"].append({
            "name": name, "f": statistic, "df1": corrected_df1, "df2": corrected_df2,
            "p": p_value, "eta": float(effect_ss / total_ss) if total_ss > 0 else None,
        })
    return result


def plot_signal_changes(
    rows, groups, units, *, y_title=None, value_label="Change",
    hover_fields=(("baseline_samples", "Usable baseline samples"),
                  ("training_samples", "Usable training samples")),
):
    """Show participant values in grouped box plots for each set."""
    figure = go.Figure()
    set_labels = [str(number) for number in sorted({row["set"] for row in rows})]
    colors = {"Pink": pink_color, "White": white_color, "Sine": sine_color}
    for group in groups:
        color = colors[group]
        outline = "#000000" if group == "White" else color
        valid_rows = [
            row for row in rows
            if row["group"] == group and row["change"] is not None
        ]
        if not valid_rows:
            continue

        figure.add_trace(go.Box(
            x=[str(row["set"]) for row in valid_rows],
            y=[row["change"] for row in valid_rows],
            name=group,
            offsetgroup=group,
            boxpoints="all" if show_datapoints else False,
            jitter=0.28,
            pointpos=0,
            fillcolor=color if group == "White" else f"rgba{(*hex_to_rgb(color), graphs.group_box_fill_opacity)}",
            marker={"color": color, "size": graphs.point_size,
                    "line": {"color": outline, "width": graphs.point_outline_width}},
            line={"color": outline},
            customdata=[
                [row["participant"], *(row[key] for key, _ in hover_fields)]
                for row in valid_rows
            ],
            hovertemplate=(
                "%{customdata[0]} · Set %{x}<br>" + value_label + " %{y:.3f}" +
                (f" {units}" if units else "") +
                "".join(
                    f"<br>{label} %{{customdata[{index}]}}"
                    for index, (_, label) in enumerate(hover_fields, start=1)
                ) + "<extra></extra>"
            ),
        ))

    figure.add_hline(y=0, line_dash="dot", line_color="#64748b")
    figure.update_xaxes(
        title_text="Training set", type="category", categoryorder="array",
        categoryarray=set_labels, tickmode="array", tickvals=set_labels,
    )
    figure.update_yaxes(title_text=y_title or f"Change from baseline ({units})")
    figure.update_layout(
        **graphs.layout_style, boxmode="group", height=graphs.hemoglobin_boxplot_height, margin={"t": 22}
    )
    figure.update_xaxes(**graphs.x_axis_style)
    figure.update_yaxes(**graphs.y_axis_style)
    return figure


# Rendering the outcome panels

def export_plot_png(figure, path):
    """Render at print resolution and record the DPI in the PNG metadata."""
    from PIL import Image

    png = figure.to_image(
        format="png", width=graphs.png_width_px, height=figure.layout.height or 450, scale=graphs.png_dpi / 96
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(png)) as image:
        image.save(path, dpi=(graphs.png_dpi, graphs.png_dpi))


def render_baseline_panel(outcomes, groups, include_plotlyjs):
    anovas = {name: mixed_anova(rows, groups) for name, rows in outcomes.items()}
    format_tables = partial(format_group_tables, units=UNITS)
    sections = []
    for name, rows in outcomes.items():
        figure = plot_signal_changes(
            rows, groups, UNITS, y_title=f"Change from baseline<br>({UNITS})"
        )
        side, measure = name.split(maxsplit=1)
        measure_name = {
            "O₂Hb": "Oxygenated Hemoglobin",
            "HHb": "Deoxygenated Hemoglobin",
            "HbT": "Total Hemoglobin",
        }[measure]
        title = f"Change in {measure_name} From Baseline ({side} Side)"
        figure.update_layout(
            title={"text": title, "x": 0.5, "xanchor": "center"},
            margin={"l": 105, "t": 62, "b": 65},
        )
        figure.update_yaxes(automargin=True, title_standoff=10)
        if save_graphs_to_png:
            signal = name.replace("₂", "2").replace(" ", "_").lower()
            export_plot_png(figure, PNG_DIRECTORY / f"hemoglobin_{signal}.png")
        chart = figure.to_html(
            full_html=False, include_plotlyjs=include_plotlyjs
        )
        include_plotlyjs = False
        anova = anovas[name]
        available = sum(row["change"] is not None for row in rows)
        sections.append(
            f"<article><h2>{name}</h2><p>{available} of {len(rows)} participant-set values available.</p>"
            f"{chart}<h3>Mixed ANOVA</h3>{format_anova_table(anova)}"
            f"{format_tables(rows, groups, anova)}</article>"
        )
    return "".join(sections)


# Report generation

def correct_set_channels(data):
    """Fit the matched short channels using the original baseline and full task window."""
    _, start, split, stop = BASELINE
    return {
        (side, tx, species): fit_matched_channel(data, side, tx, species, start, split, stop)["adjusted"]
        for side, species, transmitters in CHANNEL_GROUPS
        for tx in transmitters
    }


def append_set_results(outcomes, participant, number, data):
    _, start, split, stop = BASELINE
    corrected = correct_set_channels(data)
    for signal, args in SIGNALS.items():
        outcomes[signal].append({
            "participant": participant, "group": data["Group"], "set": number,
            **calculate_change(data, corrected, *args, start, split, stop),
        })


def write_group_report(outcomes, groups, exclusions, missing):
    content = render_baseline_panel(outcomes, groups, include_plotlyjs=True)
    excluded = ", ".join(
        f"{escape(participant)} (set {number}, {escape(side)}, {minimum:.2f}%)"
        for participant, (number, side, minimum) in exclusions.items()
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hemoglobin change and group comparisons</title>
<style>
body {{ margin: 0; background: #f1f5f9; color: #172534; font: 16px system-ui, sans-serif; }}
main {{ max-width: 1180px; margin: auto; padding: 24px; }}
header, article {{ background: white; border: 1px solid #d5dee6; border-radius: 12px;
                  padding: 22px; margin-bottom: 18px; }}
header {{ border-top: 5px solid #176779; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 18px; }}
th, td {{ padding: 8px; border-bottom: 1px solid #d5dee6; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
a {{ color: #176779; }}
</style>
</head>
<body><main>
<header>
<h1>Regressed long-channel hemoglobin change</h1>
<p><strong>Baseline −10 to 0 s · Trial 0 to 30 s</strong></p>
<p>The continuous hemoglobin signals are band-pass filtered with the existing 0.01–0.30 Hz
settings. Each set has a separate fit for each matched short and long channel.
The short channel is centered on its usable baseline mean. The task indicator is 0 in the
baseline and 1 during training. Only the fitted short-channel contribution is subtracted.</p>
<p>Motion flags are excluded from the fits and averages. The three corrected long channels
on each side are averaged at shared usable samples. HbT adds corrected O₂Hb and HHb per
transmitter before averaging. Each dot is the trial mean minus the baseline mean.</p>
<p>TSI exclusions ({len(exclusions)}) · A measured fit factor below {TSI_FIT_FACTOR_THRESHOLD}%
on either side in any available set excludes the participant. {excluded or "None"}.</p>
<p>Participants without usable recordings or set windows ({len(missing)}) ·
{escape(", ".join(missing) or "None")}.</p>
<p>Mixed ANOVA uses Group between participants and Set within participants, with complete
sets 1–10. Set and interaction tests use Greenhouse–Geisser correction. Follow-ups are shown for significant effects.</p>
</header>
{content}
</main></body>
</html>
"""
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIRECTORY / SUMMARY_NAME
    path.write_text(html, encoding="utf-8")
    return path


def write_results_workbook(outcomes, exclusions, missing):
    columns = ["signal", "participant", "group", "set", "change", "baseline_samples", "training_samples"]
    results = pd.DataFrame(
        [{"signal": name, **row} for name, rows in outcomes.items() for row in rows],
        columns=columns,
    )
    tsi_exclusions = pd.DataFrame(
        [(participant, *failure) for participant, failure in exclusions.items()],
        columns=["participant", "set", "side", "minimum_fit_factor"],
    )
    RESULTS_WORKBOOK.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS_WORKBOOK.parent) as temp:
        path = Path(temp) / RESULTS_WORKBOOK.name
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            results.to_excel(writer, sheet_name="Hemoglobin changes", index=False)
            tsi_exclusions.to_excel(writer, sheet_name="TSI exclusions", index=False)
            pd.DataFrame({"participant": missing}).to_excel(writer, sheet_name="Missing recordings", index=False)
        path.replace(RESULTS_WORKBOOK)
    return RESULTS_WORKBOOK


def read_results_workbook():
    with read_workbook_snapshot(RESULTS_WORKBOOK) as workbook:
        sheets = pd.read_excel(workbook, sheet_name=None, engine="openpyxl")
    results = sheets["Hemoglobin changes"]
    outcomes = dict.fromkeys(SIGNALS)
    for signal in outcomes:
        rows = results.loc[results["signal"] == signal].drop(columns="signal")
        outcomes[signal] = rows.astype(object).where(rows.notna(), None).to_dict("records")
    groups = [group for group in GROUP_ORDER if group in set(results["group"])]
    exclusions = {
        row.participant: (row.set, row.side, row.minimum_fit_factor)
        for row in sheets["TSI exclusions"].itertuples(index=False)
    }
    missing = sheets["Missing recordings"]["participant"].tolist()
    return outcomes, groups, exclusions, missing


def analyze_recordings():
    if create_participant_reports:
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    participants = read_included_participants(PARTICIPANTS_FILE)
    outcomes = {signal: [] for signal in SIGNALS}
    exclusions = {}
    missing = []
    for folder in iter_included_participant_folders(DATA_DIRECTORY, participants):
        try:
            recording = read_artinis_participant(folder)
        except FileNotFoundError as error:
            print(f"Skipping {folder.name}. {error}", flush=True)
            missing.append(folder.name)
            continue
        raw_sets = dict(read_participant_brain_sets(folder, recording=recording))
        if not raw_sets:
            missing.append(folder.name)
            continue
        failure = first_low_fit_factor(raw_sets)
        if failure is not None:
            exclusions[folder.name] = failure
            print(f"Skipping {folder.name}. TSI fit factor below {TSI_FIT_FACTOR_THRESHOLD}%.", flush=True)
            continue
        sets = prepare_participant_sets(folder, recording=recording)
        if save_results_excel:
            for number, data in sets.items():
                append_set_results(outcomes, folder.name, number, data)
        if create_participant_reports:
            path = write_regression_report(folder.name, sets, OUTPUT_DIRECTORY)
            print(f"Saved {path}", flush=True)
    if save_results_excel:
        print(f"Saved {write_results_workbook(outcomes, exclusions, missing)}")


def main():
    if not (create_participant_reports or create_group_results or save_results_excel):
        print("All outputs are disabled.")
        return
    if create_group_results and not save_results_excel and not RESULTS_WORKBOOK.is_file():
        raise FileNotFoundError(
            f"{RESULTS_WORKBOOK} does not exist. Set save_results_excel = True once to build it."
        )
    if create_participant_reports or save_results_excel:
        analyze_recordings()
    if create_group_results:
        print(f"Reading group results from {RESULTS_WORKBOOK}")
        print(write_group_report(*read_results_workbook()))


if __name__ == "__main__":
    main()
