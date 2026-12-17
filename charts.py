"""Part C, Task 5: the chart contract.

Three functions that each RETURN a matplotlib Figure. Nothing is ever saved or shown: the brief
accepts no image files, and the charts are checked only by the assertions in tests/test_charts.py.
Every title states the chart's finding with a number computed from the data (never typed).

  chart_city_bar(tickets)        mean resolution hours of the four metro cities, as bars
  chart_resolution_hist(tickets) the distribution of resolution_hours
  chart_corr_heatmap(features)   the correlation matrix of outputs/subscriber_features.csv

Running this file (python charts.py) builds the three figures in memory and writes only their
titles, the findings quoted in README C-3, to outputs/chart_titles.json. No image is saved.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")                     # draw off-screen: no window, no file
import matplotlib.pyplot as plt           # noqa: E402  (must come after matplotlib.use)
import pandas as pd                       # noqa: E402

TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
FEATURES_PATH = os.path.join("outputs", "subscriber_features.csv")
TITLES_PATH = os.path.join("outputs", "chart_titles.json")

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
HIST_BINS = 30


def _closed_hours(tickets):
    """resolution_hours of the closed tickets (open tickets have no value yet)."""
    return tickets["resolution_hours"].dropna()


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities as bars.
    The y-axis starts at 0 so bar lengths are honest, and there is no legend (one series only)."""
    closed = tickets[tickets["resolution_hours"].notna()]
    means = (closed[closed["city"].isin(METRO_CITIES)]
             .groupby("city")["resolution_hours"].mean()
             .reindex(METRO_CITIES))
    slowest, fastest = means.idxmax(), means.idxmin()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(means.index, means.values, color="#4C72B0")
    ax.bar_label(bars, labels=[f"{v:.1f} h" for v in means.values], padding=3)
    ax.set_ylim(0, means.max() * 1.15)      # starts at 0; headroom above the bar labels
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_xlabel("City (closed tickets)")
    ax.set_title(f"{slowest} is slowest at {means.max():.1f} h on average, "
                 f"{means.max() - means.min():.1f} h more than {fastest}")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Histogram of resolution_hours: most tickets close quickly, a long tail runs right."""
    hours = _closed_hours(tickets)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(hours, bins=HIST_BINS, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of closed tickets")
    ax.set_title(f"Median {hours.median():.1f} h, but a long right tail "
                 f"(mean {hours.mean():.1f} h, skew {hours.skew():.2f})")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of the feature table, from -1 to +1.
    The title names the feature most strongly correlated with churned."""
    corr = features.select_dtypes("number").corr()
    churn_links = corr["churned"].drop("churned")
    strongest = churn_links.abs().idxmax()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            value = corr.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.6 else "black")      # readable on dark cells
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set_title(f"Strongest link to churn: {strongest} (r = {churn_links[strongest]:.2f})")
    fig.tight_layout()
    return fig


def main():
    """Write the three chart titles (text only) for README C-3. Every figure is closed unsaved."""
    tickets = pd.read_csv(TICKETS_PATH)
    features = pd.read_csv(FEATURES_PATH)
    titles = {}
    for name, build, data in [("chart_city_bar", chart_city_bar, tickets),
                              ("chart_resolution_hist", chart_resolution_hist, tickets),
                              ("chart_corr_heatmap", chart_corr_heatmap, features)]:
        fig = build(data)
        titles[name] = fig.axes[0].get_title()
        plt.close(fig)
    os.makedirs(os.path.dirname(TITLES_PATH), exist_ok=True)
    with open(TITLES_PATH, "w", encoding="utf-8") as f:
        json.dump(titles, f, indent=2)
    print(f"Wrote {TITLES_PATH}")
    for name, title in titles.items():
        print(f"  {name}: {title}")


if __name__ == "__main__":
    main()