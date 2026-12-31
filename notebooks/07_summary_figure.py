"""Draw the summary figure shown in the README.

Left: how often theory and application keywords occur, by year (same keyword
lists and method as notebook 06). Right: share of abstracts with an ethics
keyword, by period (same keywords as ``03_limitation_framing.py``).

Needs ``data/processed/cleaned_dataset.parquet``. Run::

    python notebooks/07_summary_figure.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_dataset.parquet"
FIGURE_PATH = ROOT / "outputs" / "figures" / "summary_trends.png"

THEORY = ["theory", "hypothesis", "framework", "approach", "theorem"]
APPLICATION = ["application", "dataset", "experiment", "implement"]
ETHICS = ["bias", "fairness", "ethical", "privacy", "risk", "harm", "safety", "societal"]

BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def keyword_rate(df, terms):
    """Return keyword occurrences per 1,000 tokens for each year."""
    hits = df["text"].apply(lambda text: sum(text.count(term) for term in terms))
    return hits.groupby(df["year"]).sum() / df["tokens"].groupby(df["year"]).sum() * 1000


def share_with(df, terms):
    """Return the percentage of abstracts in each period with any keyword."""
    present = df["text"].apply(lambda text: any(term in text for term in terms))
    return present.groupby(df["period"]).mean() * 100


def main():
    """Load the corpus from 2000 onwards and save the two-panel figure."""
    df = pd.read_parquet(DATA_PATH)
    df = df[df["year"] >= 2000].copy()
    df["tokens"] = df["abstract"].apply(len)
    df["text"] = df["abstract"].apply(" ".join)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))

    for terms, colour, name in ((THEORY, BLUE, "Theory"), (APPLICATION, ORANGE, "Application")):
        rate = keyword_rate(df, terms)
        left.plot(rate.index, rate.values, color=colour, linewidth=2, label=name)
        left.annotate(name, (rate.index[-1], rate.values[-1]), xytext=(6, 0),
                      textcoords="offset points", va="center", color=INK)
    left.set_title("Application words overtake theory words in 2017", loc="left", color=INK)
    left.set_ylabel("Occurrences per 1,000 tokens", color=MUTED)
    left.set_ylim(0)
    left.set_xlim(2000, 2025)
    left.set_xticks(range(2000, 2022, 5))
    left.legend(frameon=False, loc="lower left")

    ethics = share_with(df, ETHICS).rename({"2020-2024": "2020-2021"})
    bars = right.bar(ethics.index, ethics.values, color=BLUE, width=0.6)
    right.bar_label(bars, fmt="%.1f%%", padding=3, color=INK)
    right.set_title("Ethics words appear in more abstracts each period since 2010", loc="left", color=INK)
    right.set_ylabel("Share of abstracts (%)", color=MUTED)

    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e1e0d9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED)

    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURE_PATH, dpi=160)
    print("Saved", FIGURE_PATH)


if __name__ == "__main__":
    main()
