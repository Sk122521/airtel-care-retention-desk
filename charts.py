import matplotlib

matplotlib.use("Agg")                
import matplotlib.pyplot as plt      

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
HIST_BINS = 30


def _closed_hours(tickets):
  
    return tickets["resolution_hours"].dropna()


def chart_city_bar(tickets):
    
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