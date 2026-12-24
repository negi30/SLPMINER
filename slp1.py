import time
import random
import requests
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from collections import defaultdict
from itertools import combinations

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.4,
})

# ─────────────────────────────────────────────
# 1.  DOWNLOAD & PARSE
# ─────────────────────────────────────────────
URL = "https://www.philippe-fournier-viger.com/spmf/publicdatasets/T10I4D100K.txt"

print("Downloading T10I4D100K …")
r = requests.get(URL, timeout=60)
r.raise_for_status()

transactions = []
for line in r.text.strip().splitlines():
    items = line.strip().split()
    if items:
        transactions.append([int(x) for x in items])

print(f"  Loaded {len(transactions):,} transactions\n")


# ─────────────────────────────────────────────
# 2.  ALGORITHM IMPLEMENTATIONS
# ─────────────────────────────────────────────

# ── 2a. Standard SPM — PrefixSpan ─────────────
def prefixspan(db, min_sup_count):
    """
    Simplified PrefixSpan for sequential pattern mining.
    db: list of sequences, each sequence = list of items (singletons here).
    Returns list of (pattern, support_count).
    """
    results = []

    def _count(db_proj, item):
        return sum(1 for seq in db_proj if item in seq)

    def _project(db_proj, item):
        projected = []
        for seq in db_proj:
            try:
                idx = seq.index(item)
                if idx + 1 < len(seq):
                    projected.append(seq[idx + 1:])
            except ValueError:
                pass
        return projected

    # gather frequent 1-patterns
    counts = defaultdict(int)
    for seq in db:
        for item in set(seq):
            counts[item] += 1

    freq_1 = [(item, cnt) for item, cnt in counts.items() if cnt >= min_sup_count]

    def _mine(prefix, db_proj, parent_items):
        item_counts = defaultdict(int)
        for seq in db_proj:
            for item in set(seq):
                item_counts[item] += 1
        for item, cnt in item_counts.items():
            if cnt >= min_sup_count:
                pattern = prefix + [item]
                results.append((pattern, cnt))
                proj = _project(db_proj, item)
                if proj:
                    _mine(pattern, proj, item_counts)

    for item, cnt in freq_1:
        results.append(([item], cnt))
        proj = _project(db, item)
        if proj:
            _mine([item], proj, {})

    return results


# ── 2b. SLPMiner — length-decreasing support ──
def slpminer(db, base_min_sup, decay=0.75, max_len=6):
    """
    SLPMiner approximation: uses a length-decreasing support constraint.
    Longer patterns are mined with progressively lower minimum support,
    allowing rare but long patterns to be found efficiently.

    base_min_sup : minimum support for length-1 patterns
    decay        : multiplier applied per extra pattern length
                   e.g. decay=0.75 → len-2 uses 0.75*base, len-3 uses 0.5625*base
    """
    n = len(db)
    results = []

    def sup_for_len(length):
        return max(2, int(base_min_sup * (decay ** (length - 1)) * n))

    def _count(db_proj, item):
        return sum(1 for seq in db_proj if item in seq)

    def _project(db_proj, item):
        projected = []
        for seq in db_proj:
            try:
                idx = seq.index(item)
                if idx + 1 < len(seq):
                    projected.append(seq[idx + 1:])
            except ValueError:
                pass
        return projected

    counts = defaultdict(int)
    for seq in db:
        for item in set(seq):
            counts[item] += 1

    min_sup_1 = sup_for_len(1)

    def _mine(prefix, db_proj):
        cur_len = len(prefix) + 1
        if cur_len > max_len:
            return
        min_sup_cur = sup_for_len(cur_len)
        item_counts = defaultdict(int)
        for seq in db_proj:
            for item in set(seq):
                item_counts[item] += 1
        for item, cnt in item_counts.items():
            if cnt >= min_sup_cur:
                pattern = prefix + [item]
                results.append((pattern, cnt))
                proj = _project(db_proj, item)
                if proj:
                    _mine(pattern, proj)

    for item, cnt in counts.items():
        if cnt >= min_sup_1:
            results.append(([item], cnt))
            proj = _project(db, item)
            if proj:
                _mine([item], proj)

    return results


# ─────────────────────────────────────────────
# 3.  BENCHMARK
# ─────────────────────────────────────────────
DATASET_SIZES   = [5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000]
MIN_SUP_LEVELS  = [0.01, 0.005]   # 1 % and 0.5 %
DECAY           = 0.75

print("Running benchmark …\n")
print(f"{'Size':>10} {'Support':>10} {'SPM(s)':>10} {'SLP(s)':>10} {'Speedup':>10}")
print("-" * 55)

records = []

for sup in MIN_SUP_LEVELS:
    for size in DATASET_SIZES:
        sample = transactions[:size]
        min_cnt = max(2, int(sup * size))

        # SPM timing
        t0 = time.perf_counter()
        spm_result = prefixspan(sample, min_cnt)
        spm_time = time.perf_counter() - t0

        # SLPMiner timing
        t0 = time.perf_counter()
        slp_result = slpminer(sample, sup, decay=DECAY)
        slp_time = time.perf_counter() - t0

        speedup = spm_time / slp_time if slp_time > 0 else float("inf")

        print(
            f"{size:>10,} {sup*100:>9.1f}% "
            f"{spm_time:>10.3f} {slp_time:>10.3f} {speedup:>9.2f}×"
        )

        records.append({
            "size": size,
            "support": sup,
            "spm_time": spm_time,
            "slp_time": slp_time,
            "speedup": speedup,
            "spm_patterns": len(spm_result),
            "slp_patterns": len(slp_result),
        })

df = pd.DataFrame(records)
print()


# ─────────────────────────────────────────────
# 4.  VISUALISATION
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "SLPMiner vs SPM — Runtime Scaling on IBM Quest T10I4D100K",
    fontsize=14, fontweight="bold", y=1.01
)

COLORS = {"spm": "#3266ad", "slp": "#1D9E75", "speedup": "#534AB7"}
SUP_LABELS = {0.01: "1%", 0.005: "0.5%"}
MARKERS    = {"spm": "o", "slp": "^"}

# ── Plot 1 & 2: Runtime curves per support level ──
for idx, sup in enumerate(MIN_SUP_LEVELS):
    ax = axes[0][idx]
    sub = df[df["support"] == sup]
    sz  = sub["size"] / 1_000   # in thousands

    ax.plot(sz, sub["spm_time"], color=COLORS["spm"],
            marker=MARKERS["spm"], linewidth=2, label="SPM (PrefixSpan)")
    ax.plot(sz, sub["slp_time"], color=COLORS["slp"],
            marker=MARKERS["slp"], linewidth=2, linestyle="--", label="SLPMiner")

    ax.fill_between(sz, sub["spm_time"], sub["slp_time"],
                    alpha=0.08, color=COLORS["spm"])

    ax.set_title(f"Runtime — min_support = {SUP_LABELS[sup]}", fontsize=12)
    ax.set_xlabel("Dataset size (×1K sequences)")
    ax.set_ylabel("Runtime (seconds)")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}K"))

# ── Plot 3: Speedup ratio across sizes ────────
ax = axes[1][0]
width = 0.35
x = np.arange(len(DATASET_SIZES))

for i, sup in enumerate(MIN_SUP_LEVELS):
    sub = df[df["support"] == sup]
    offset = (i - 0.5) * width
    bars = ax.bar(x + offset, sub["speedup"].values, width,
                  label=f"Support = {SUP_LABELS[sup]}",
                  color=COLORS["speedup"], alpha=0.75 - i * 0.2,
                  edgecolor=COLORS["speedup"], linewidth=0.8)
    for bar, val in zip(bars, sub["speedup"].values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.1f}×", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels([f"{s//1000}K" for s in DATASET_SIZES])
ax.set_xlabel("Dataset size")
ax.set_ylabel("Speedup (SPM / SLPMiner)")
ax.set_title("Speedup ratio of SLPMiner over SPM", fontsize=12)
ax.legend(fontsize=10)
ax.axhline(1, color="gray", linewidth=0.8, linestyle=":")

# ── Plot 4: Pattern count comparison ──────────
ax = axes[1][1]
sup = 0.01
sub = df[df["support"] == sup]
sz  = sub["size"] / 1_000

ax.plot(sz, sub["spm_patterns"],  color=COLORS["spm"],
        marker=MARKERS["spm"], linewidth=2, label="SPM patterns")
ax.plot(sz, sub["slp_patterns"],  color=COLORS["slp"],
        marker=MARKERS["slp"], linewidth=2, linestyle="--", label="SLPMiner patterns")

ax.set_title(f"Pattern count — min_support = {SUP_LABELS[sup]}", fontsize=12)
ax.set_xlabel("Dataset size (×1K sequences)")
ax.set_ylabel("Number of patterns found")
ax.legend(fontsize=10)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}K"))

plt.tight_layout()
plt.savefig("slpminer_vs_spm_benchmark.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → slpminer_vs_spm_benchmark.png")


# ─────────────────────────────────────────────
# 5.  SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n── Summary (min_support = 1%) ──────────────────────────")
sub = df[df["support"] == 0.01][
    ["size", "spm_time", "slp_time", "speedup", "spm_patterns", "slp_patterns"]
].copy()
sub["size"] = sub["size"].apply(lambda x: f"{x:,}")
sub.columns = ["Size", "SPM (s)", "SLPMiner (s)", "Speedup", "SPM patterns", "SLPMiner patterns"]
sub = sub.set_index("Size")
print(sub.to_string(float_format="{:.3f}".format))
