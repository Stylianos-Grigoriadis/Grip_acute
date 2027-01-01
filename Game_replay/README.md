# Handgrip practice replay

Run play_game.py directly in PyCharm. Select the local Python 3.14 interpreter with Tk, Pillow, numpy, pandas and openpyxl. No encoder is needed. The player finds the OneDrive study Data folder automatically and reads only the selected recording.

Choose condition, participant and set. Dragging pauses playback. For a precise frame enter seconds and press Enter or Go (s). Save frame pauses and writes the displayed 960 × 540 image to output/frames without controls. Filenames contain study IDs and seconds to six decimals. Repeated saves get suffixes. Keep filenames private.

DEFAULTS, SET, SCREEN and WINDOW are editable near the top of play_game.py. The replay uses unfiltered recorded Performance and interpolates force at display time without lag correction. The analysis uses a separate 15 Hz low-pass filter. The pink path connects nonnegative recorded target events only. The marker is anchored at x=140 inside a total 4.5-second view. Artwork scale, clipping, interpolation, latency and preview width are provisional. A 60% MVC ceiling is consistent with the recordings. The design code uses 70% to generate screen positions. This reconstruction is not a screen capture.

## Separate exports

Run replay.py --check for data validation. Use replay.py --ids Pink_10 --set 1 --snapshot 12 --format still for PNG and CSV files. The events CSV matches target events to nearest force samples, preferring earlier ties. The signals CSV retains the force time base. Batch reruns replace matching batch outputs. Interactive screenshots are separate.

Run replay.py without arguments for three example AVIs. For MP4 only install imageio-ffmpeg and use --format mp4. See --help for --data, --window, --screen and --fps.
