from math import isfinite

import matplotlib.pyplot as plt
import pandas as pd

from User_data_qualification_process_HTML import (
    data_directory,
    low_pass_filter_frequency,
    participants_excel_path,
    read_and_preprocess_perturbation_file,
    sampling_frequency,
)


PARTICIPANT = "Sine_1"
PHASE = "Pre"  # Pre or Post
UP_TRIAL = 2
DOWN_TRIAL = 2
SCREEN_MAX_MVC_PERCENT = 60
full_trials_assessment = True
TARGET_TOLERANCE_PP = 2.0  # Percentage points on the screen scale.


def participant_mvc(participants, participant):
    mvc_values = participants.loc[participants["ID"].eq(participant), "MVC"]
    if len(mvc_values) != 1:
        raise ValueError(f"Expected one MVC entry for {participant} in {participants_excel_path}")
    mvc = pd.to_numeric(mvc_values.iloc[0], errors="coerce")
    if not isfinite(mvc) or mvc <= 0:
        raise ValueError(f"MVC must be a positive number for {participant}")
    return mvc


def assess_perturbation_targets(participants):
    trial_paths = sorted(data_directory.glob("*/Grip data/*_Pert_*_*.csv"))
    expected_screen_levels = {"down": (16, 50), "up": (50, 83)}
    expected_mvc_levels = {"down": (10, 30), "up": (30, 50)}
    mvc_tolerance = TARGET_TOLERANCE_PP * SCREEN_MAX_MVC_PERCENT / 100
    passed = 0
    skipped = 0
    print(f"Screen target assessment (tolerance ±{TARGET_TOLERANCE_PP:g} percentage points)")
    print("Expected down / baseline / up: 16% / 50% / 83% screen, 10% / 30% / 50% MVC.")

    for path in trial_paths:
        participant = path.parents[1].name
        trial = f"{participant} / {path.name}"
        try:
            direction = path.stem.rsplit("_", 2)[1]
            expected_screen = expected_screen_levels[direction]
            expected_mvc = expected_mvc_levels[direction]
            mvc = participant_mvc(participants, participant)
            targets = pd.read_csv(path, skiprows=2, usecols=["ClosestSampleTime", "Target"])
            # Match the synchronization function's exclusion of negative target times.
            levels = targets.loc[targets["ClosestSampleTime"].ge(0), "Target"].dropna()
            mvc_levels = sorted(levels.unique() / mvc * 100)
            screen_levels = [level * 100 / SCREEN_MAX_MVC_PERCENT for level in mvc_levels]
        except (OSError, ValueError, KeyError) as error:
            skipped += 1
            print(f"Could not assess {trial} ({error})")
            continue

        if len(screen_levels) == len(expected_screen) and all(
            abs(screen - target_screen) <= TARGET_TOLERANCE_PP
            and abs(mvc_level - target_mvc) <= mvc_tolerance
            for screen, target_screen, mvc_level, target_mvc in zip(
                screen_levels, expected_screen, mvc_levels, expected_mvc
            )
        ):
            passed += 1
        else:
            measured = ", ".join(
                f"{screen:.1f}% screen ({level:.1f}% MVC)"
                for screen, level in zip(screen_levels, mvc_levels)
            ) or "none"
            print(f"Outside tolerance: {trial} | observed {measured}")

    failed = len(trial_paths) - passed - skipped
    print(f"Found {len(trial_paths)} trials. Passed {passed}, outside tolerance {failed}, skipped {skipped}.")


if __name__ == "__main__":
    participants = pd.read_excel(participants_excel_path, usecols=["ID", "MVC"])
    if full_trials_assessment:
        assess_perturbation_targets(participants)
    mvc = participant_mvc(participants, PARTICIPANT)

    grip_dir = data_directory / PARTICIPANT / "Grip data"
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4))
    target_levels = set()

    for ax, direction, number in zip(axes, ("up", "down"), (UP_TRIAL, DOWN_TRIAL)):
        csv_path = grip_dir / f"{PHASE}_Pert_{direction}_{number}.csv"
        data = read_and_preprocess_perturbation_file(
            csv_path, sampling_frequency, low_pass_filter_frequency
        )
        force_percent = data["Performance"] / mvc * 100
        target_percent = data["Target"] / mvc * 100
        target_levels.update(target_percent.dropna().unique())
        ax.plot(data["Time"], force_percent, color="#245879", label="Grip force")
        ax.step(data["ClosestSampleTime"], target_percent, where="post",
                color="#a33260", linestyle="--", label="Target")
        ax.set_title(f"{direction.capitalize()}ward perturbation (trial {number})")
        ax.set_xlabel("Trial time (s)")

    levels = sorted(target_levels)
    axes[0].set_yticks(levels, labels=[f"{level:.1f}%" for level in levels])
    axes[0].set_ylabel("Force (% MVC)")
    axes[0].legend(frameon=False)
    screen_axis = axes[1].secondary_yaxis(
        "right",
        functions=(
            lambda mvc_percent: mvc_percent * 100 / SCREEN_MAX_MVC_PERCENT,
            lambda screen_percent: screen_percent * SCREEN_MAX_MVC_PERCENT / 100,
        ),
    )
    screen_axis.set_ylabel("Screen (%)")
    screen_levels = [level * 100 / SCREEN_MAX_MVC_PERCENT for level in levels]
    screen_axis.set_yticks(screen_levels, labels=[f"{level:.1f}%" for level in screen_levels])
    lower, upper = axes[0].get_ylim()
    axes[0].set_ylim(min(lower, 0), max(upper, SCREEN_MAX_MVC_PERCENT))
    fig.suptitle(f"{PARTICIPANT} | {PHASE}-practice")
    fig.tight_layout()
    plt.show()
