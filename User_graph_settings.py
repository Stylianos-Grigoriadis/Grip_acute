"""Visual settings shared by the force and hemoglobin plots."""

font_family = "Open Sans, verdana, arial, sans-serif"
font_color = "#2A3F5F"
plot_template = "plotly_white"
title_font_size = 17
subplot_title_font_size = 16
x_axis_label_size = 14
y_axis_label_size = 14
x_tick_label_size = 12
y_tick_label_size = 12
legend_font_size = 12

point_size = 7
point_outline_width = 1
group_box_fill_opacity = 0.24
sem_opacity = {"Sine": 0.20, "Pink": 0.12, "White": 0.12}

training_plot_height = 395
perturbation_plot_height = 395
hemoglobin_boxplot_height = 395
hemoglobin_participant_plot_height = 1120
png_width_px = 1000
png_dpi = 600

pink_color = "#D95690"
white_color = "#FFFFFF"
sine_color = "#000000"
GROUP_ORDER = ("Sine", "Pink", "White")

# Asterisk style: size in pixels, vertical distances in plot units.
# Use None for automatic spacing based on the range of the plotted data.
asterisk_size_px = 30
sine_asterisk_size_px = 30  # None uses asterisk_size_px.
pink_asterisk_size_px = 30
white_asterisk_size_px = 25
training_asterisk_y_offset = None      # Distance above the highest band at that set (% MVC).
training_asterisk_y_spacing = 0.7     # Distance between stacked asterisks (% MVC).
perturbation_asterisk_y_offset = None  # Distance above the bracket (percentage points).


layout_style = {
    "template": plot_template,
    "font": {"family": font_family, "color": font_color},
    "title_font": {"size": title_font_size},
    "legend_font": {"size": legend_font_size},
}
x_axis_style = {"tickfont": {"size": x_tick_label_size}, "title_font": {"size": x_axis_label_size}}
y_axis_style = {"tickfont": {"size": y_tick_label_size}, "title_font": {"size": y_axis_label_size}}
