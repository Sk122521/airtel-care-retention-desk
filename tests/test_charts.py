import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist  # noqa: E402

TICKETS_PATH = "data/clean/tickets.csv"
FEATURES_PATH = "outputs/subscriber_features.csv"


def title_has_a_digit(ax):
    return any(ch.isdigit() for ch in ax.get_title())


# ---------------------------------------------------------------- bar chart

def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(pd.read_csv(TICKETS_PATH))
    ax = fig.axes[0]
    assert title_has_a_digit(ax)
    plt.close(fig)


def test_city_bar_y_axis_starts_at_zero():
    fig = chart_city_bar(pd.read_csv(TICKETS_PATH))
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    plt.close(fig)


def test_city_bar_has_no_legend():
    fig = chart_city_bar(pd.read_csv(TICKETS_PATH))
    ax = fig.axes[0]
    assert ax.get_legend() is None
    plt.close(fig)


# ---------------------------------------------------------------- histogram

def test_resolution_hist_title_has_a_digit():
    fig = chart_resolution_hist(pd.read_csv(TICKETS_PATH))
    ax = fig.axes[0]
    assert title_has_a_digit(ax)
    plt.close(fig)


def test_resolution_hist_has_more_than_5_bars():
    fig = chart_resolution_hist(pd.read_csv(TICKETS_PATH))
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    plt.close(fig)


# ---------------------------------------------------------------- heatmap

def test_corr_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(pd.read_csv(FEATURES_PATH))
    ax = fig.axes[0]                      # axes[0] is the heatmap; the colour bar is axes[1]
    assert title_has_a_digit(ax)
    plt.close(fig)