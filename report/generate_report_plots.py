#!/home/spaceeramaster/HPCproj_backup/.venv/bin/python3
"""
Generate publication-grade figures for the ACM SIG Proceedings report.
Reads experimental results from results/baseline/ and results/improved/
and outputs both vector PDF and 300-DPI PNG files into report/figures/.
"""

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_config")
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE / "scripts"))
import analyze_results as ar

OUT_DIR = Path(__file__).resolve().parent / "figures"

GRAPH_ORDER = ["dblp-2010", "in-2004", "soc-LiveJournal1", "cage15", "kron_g500-logn21"]
SHORT_NAME = {
    "dblp-2010": "dblp-2010",
    "in-2004": "in-2004",
    "soc-LiveJournal1": "soc-LJ1",
    "cage15": "cage15",
    "kron_g500-logn21": "kron-21",
}
SHORT_WITH_EDGES = {
    "dblp-2010": "dblp-2010\n(1.6M)",
    "in-2004": "in-2004\n(16.9M)",
    "soc-LiveJournal1": "soc-LJ1\n(69.0M)",
    "cage15": "cage15\n(99.2M)",
    "kron_g500-logn21": "kron-21\n(182.1M)",
}

# Colorblind-friendly academic palette
COLORS = {
    "dblp-2010": "#0F766E",        # Teal
    "in-2004": "#1D4ED8",          # Royal Blue
    "soc-LiveJournal1": "#D97706", # Amber
    "cage15": "#BE123C",           # Crimson
    "kron_g500-logn21": "#6D28D9", # Indigo
}
MARKERS = {
    "dblp-2010": "s",
    "in-2004": "o",
    "soc-LiveJournal1": "^",
    "cage15": "v",
    "kron_g500-logn21": "D",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "#FFFFFF",
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def load_mode_data(mode: str) -> dict:
    d = WORKSPACE / "results" / mode
    raw_csv = d / "raw.csv"
    mem_file = d / "memory_results.txt"
    ins_stats, phase_data = ar.analyze_insert_updates(raw_csv)
    del_stats = ar.analyze_delete_updates(raw_csv, mem_file)
    init_stats = ar.analyze_init(raw_csv)
    amdahl_list, _ = ar.analyze_amdahl_and_hotspots(phase_data)
    amdahl_stats = {
        (row["graph"], row["batch_size"]): {
            "total_ms": row["total_ms"],
            "host_ms": row["host_serial_ms"],
            "gpu_ms": max(0.0, row["total_ms"] - row["host_serial_ms"]),
        }
        for row in amdahl_list
    }
    mem_stats = ar.analyze_memory(mem_file)
    bfs_raw, spmv_raw = ar.analyze_bfs_spmv(d / "bfs_spmv_results.txt")
    bfs_stats = {
        g: {
            "ratio": float(v["Speedup_vs_CSR"].rstrip("x")),
            "mteps": float(v["Hornet_MTEPS"]),
        }
        for g, v in bfs_raw.items()
    }
    spmv_stats = {
        g: {
            "ratio": float(v["Speedup_vs_CSR"].rstrip("x")),
        }
        for g, v in spmv_raw.items()
    }
    tc_raw = ar.analyze_tc(d / "tc_results.txt")
    tc_stats = {
        k: {
            "total_ms": float(v["total_ms"]),
            "rate": float(v["rate_upd_s"]),
            "delta": int(v["delta_triangles"]),
        }
        for k, v in tc_raw.items()
    }
    kt_raw = ar.analyze_ktruss(d / "ktruss_results.txt")
    ktruss_stats = {
        g: {
            "total_ms": float(v["total_ms"]),
            "peak_rate": float(v["peak_rate_upd_s"]),
            "steps": int(v["steps"]),
            "deleted": int(v["total_deleted"]),
        }
        for g, v in kt_raw.items()
    }
    return {
        "insert": ins_stats,
        "delete": del_stats,
        "init": init_stats,
        "amdahl": amdahl_stats,
        "memory": mem_stats,
        "bfs": bfs_stats,
        "spmv": spmv_stats,
        "tc": tc_stats,
        "ktruss": ktruss_stats,
    }


def load_phase_medians(mode: str, graph: str, batches: list[int]) -> dict:
    raw_csv = WORKSPACE / "results" / mode / "raw.csv"
    agg = defaultdict(list)
    with open(raw_csv, "r") as f:
        for r in csv.DictReader(f):
            if r["graph"] == graph and r["flags"] == "--graph-dedup":
                b = int(r["batch_size"])
                if b in batches:
                    agg[(b, r["phase"])].append(float(r["time_ms"]))
    return {k: float(np.median(v)) for k, v in agg.items()}


def parse_all_memory_exps(mem_file: Path) -> dict:
    """Return {(graph, ba_exp): dict of metrics}."""
    out = {}
    pat = re.compile(
        r"\[MEMORY_SUMMARY BA_EXP=(\d+)\]\s+Graph=(\S+)\s+\|V\|=(\d+)\s+\|E\|=(\d+)\s+"
        r"sum_deg=\d+\s+sum_pow2=\d+\s+block_util=([\d.]+)\s+ba_allocated_edges=(\d+)\s+"
        r"ba_util=([\d.]+)\s+overall_util=([\d.]+)\s+ba_count=(\d+)\s+vram_used_bytes=(\d+)\s+"
        r"hornet_bpe=([\d.]+)\s+csr_bytes=(\d+)\s+csr_bpe=([\d.]+)"
    )
    with open(mem_file, "r") as f:
        for line in f:
            m = pat.search(line)
            if m:
                ba_exp = int(m.group(1))
                g = m.group(2)
                out[(g, ba_exp)] = {
                    "nV": int(m.group(3)),
                    "nE": int(m.group(4)),
                    "block_util": float(m.group(5)) * 100.0,
                    "ba_util": float(m.group(7)) * 100.0,
                    "overall_util": float(m.group(8)) * 100.0,
                    "ba_count": int(m.group(9)),
                    "vram_mb": int(m.group(10)) / (1024.0 ** 2),
                    "hornet_bpe": float(m.group(11)),
                    "csr_bpe": float(m.group(13)),
                }
    return out


# ------------------------------------------------------------------------------
# Figure 1: Vertical 2x1 Insert & Delete Throughput Scaling (Single-column figure)
# ------------------------------------------------------------------------------
def plot_fig1_throughput_scaling(base: dict, imp: dict) -> None:
    fig, (ax_ins, ax_del) = plt.subplots(2, 1, figsize=(5.3, 6.6), sharex=True)

    panels = [
        (
            ax_ins,
            base["insert"],
            imp["insert"],
            "(a) Dynamic Batch Insert (With Deduplication)",
            "Batch Size (edges inserted)",
            "Opt Peak: 880.2M upd/s\n(10.67x at 1M on dblp-2010)",
        ),
        (
            ax_del,
            base["delete"],
            imp["delete"],
            "(b) Dynamic Batch Delete (Effective Batch Size)",
            "Effective Batch Size, min(B, |E|)",
            "Opt Peak: 1.03B upd/s* (dblp 1.62M*)\n626.5M upd/s at 10M (in-2004)",
        ),
    ]

    for idx, (ax, b_dict, i_dict, title, xlabel, note) in enumerate(panels):
        for g in GRAPH_ORDER:
            col = COLORS[g]
            mkr = MARKERS[g]
            b_x = sorted(b for (gr, b) in b_dict if gr == g)
            b_y = [b_dict[(g, b)]["rate_med"] for b in b_x]
            i_x = sorted(b for (gr, b) in i_dict if gr == g)
            i_y = [i_dict[(g, b)]["rate_med"] for b in i_x]

            ax.plot(
                b_x, b_y, linestyle="--", linewidth=1.45, alpha=0.62,
                color=col, marker=mkr, markersize=4.3,
                markerfacecolor="white", markeredgewidth=1.2,
            )
            ax.plot(
                i_x, i_y, linestyle="-", linewidth=2.1, alpha=0.96,
                color=col, marker=mkr, markersize=5.2,
                markeredgecolor="white", markeredgewidth=0.5,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.7, 2.2e7)
        ax.set_ylim(1e3, 3.0e9)
        ax.grid(True, which="major", linestyle="-", color="#CBD5E1", alpha=0.75, linewidth=0.7)
        ax.grid(True, which="minor", linestyle=":", color="#E2E8F0", alpha=0.85, linewidth=0.5)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.set_ylabel("Median Rate (upd/s, log)", fontsize=8.8)
        if idx == 1:
            ax.set_xlabel("Batch Size / Effective min(B, |E|)", fontsize=9.0, labelpad=5)
        ax.tick_params(labelsize=8.5)

        ax.text(
            0.03, 0.94, note, transform=ax.transAxes,
            fontsize=7.9, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.8),
        )

    style_handles = [
        mlines.Line2D([], [], color="#1E293B", linestyle="-", linewidth=2.0, marker="o", markersize=4.8, label="Optimized (Solid)"),
        mlines.Line2D([], [], color="#1E293B", linestyle="--", linewidth=1.4, alpha=0.65, marker="o", markerfacecolor="white", markersize=4.3, label="Baseline (Dashed)"),
    ]
    graph_handles = [
        mlines.Line2D([], [], color=COLORS[g], linestyle="-", linewidth=1.9, marker=MARKERS[g], markersize=5.0, label=SHORT_NAME[g])
        for g in GRAPH_ORDER
    ]
    fig.legend(
        handles=style_handles + graph_handles,
        loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=7.8, columnspacing=0.9, handlelength=1.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    save_fig(fig, "fig1_throughput_scaling")


# ------------------------------------------------------------------------------
# Figure 2: CSR Initialization Time & Speedup (Single-column figure)
# ------------------------------------------------------------------------------
def plot_fig2_csr_init(base: dict, imp: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.35))
    x = np.arange(len(GRAPH_ORDER))
    w = 0.33
    off = 0.20

    b_ms = [base["init"][g]["total_ms"] for g in GRAPH_ORDER]
    i_vloop = [imp["init"][g]["vloop_ms"] for g in GRAPH_ORDER]
    i_dcopy = [imp["init"][g]["dcopy_ms"] for g in GRAPH_ORDER]
    i_other = [max(0.0, imp["init"][g]["total_ms"] - imp["init"][g]["vloop_ms"] - imp["init"][g]["dcopy_ms"]) for g in GRAPH_ORDER]
    i_tot = [imp["init"][g]["total_ms"] for g in GRAPH_ORDER]

    ax.bar(x - off, b_ms, width=w, color="#64748B", edgecolor="white", linewidth=0.8, label="Baseline (Serial CPU + Sync Copy)")
    ax.bar(x + off, i_vloop, width=w, color="#0F766E", edgecolor="white", linewidth=0.8, label="Optimized: OpenMP Parallel Prep")
    ax.bar(x + off, np.array(i_dcopy) + np.array(i_other), bottom=i_vloop, width=w, color="#2563EB", edgecolor="white", linewidth=0.8, label="Optimized: Async Pool + Device Copy")

    for idx, (bm, im) in enumerate(zip(b_ms, i_tot)):
        spd = bm / im
        ax.text(idx - off, bm + 9, f"{bm:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#475569")
        ax.text(idx + off + 0.03, im + 9, f"{im:.1f}\n({spd:.1f}x)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0F766E")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_WITH_EDGES[g] for g in GRAPH_ORDER], fontsize=8.2)
    ax.set_xlim(-0.55, len(GRAPH_ORDER) - 0.35)
    ax.set_ylim(0, max(b_ms) * 1.18)
    ax.set_ylabel("Initialization Time (ms) — Lower is Better", fontsize=8.8)
    ax.set_title("CSR-to-Hornet Initialization Latency & Speedup", fontsize=9.8, fontweight="bold", pad=32)
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.8,
    )
    fig.tight_layout()
    save_fig(fig, "fig2_csr_init_speedup")


# ------------------------------------------------------------------------------
# Figure 3: Normalized Insert Phase Breakdown on in-2004 (Single-column figure)
# ------------------------------------------------------------------------------
def plot_fig3_phase_breakdown() -> None:
    batches = [10_000, 1_000_000, 10_000_000]
    batch_labels = ["10K Edges", "1M Edges", "10M Edges\n(Slab Overflow)"]
    b_med = load_phase_medians("baseline", "in-2004", batches)
    i_med = load_phase_medians("improved", "in-2004", batches)

    def extract_pcts(med: dict, b: int, base_tot: float):
        tot = med[(b, "insert_total")]
        prep = med[(b, "insert_preprocess")]
        h2d = med[(b, "insert_h2d_copy")]
        host = med[(b, "insert_host_alloc")] + med[(b, "insert_host_free")]
        gpu_work = max(0.0, tot - prep - h2d - host)
        scale = 100.0 / base_tot
        return [prep * scale, gpu_work * scale, h2d * scale, host * scale], tot

    b_stacks, i_stacks, b_tots, i_tots = [], [], [], []
    for b in batches:
        btot = b_med[(b, "insert_total")]
        bv, bt = extract_pcts(b_med, b, btot)
        iv, it = extract_pcts(i_med, b, btot)
        b_stacks.append(bv)
        i_stacks.append(iv)
        b_tots.append(bt)
        i_tots.append(it)

    b_arr = np.array(b_stacks)
    i_arr = np.array(i_stacks)

    fig, ax = plt.subplots(figsize=(5.8, 3.55))
    x = np.arange(len(batches))
    w = 0.29
    off = 0.19

    phase_specs = [
        ("GPU Preprocess (Sort/Dedup)", "#1E3A8A"),
        ("GPU Plan, Realloc & Merge", "#0F766E"),
        ("Slab H2D Metadata Copy", "#D97706"),
        ("CPU Host Alloc + Free", "#BE123C"),
    ]

    b_bot = np.zeros(len(batches))
    i_bot = np.zeros(len(batches))
    for k, (lbl, col) in enumerate(phase_specs):
        ax.bar(x - off, b_arr[:, k], bottom=b_bot, width=w, color=col, edgecolor="white", linewidth=0.7, label=lbl)
        ax.bar(x + off, i_arr[:, k], bottom=i_bot, width=w, color=col, edgecolor="white", linewidth=0.7)
        b_bot += b_arr[:, k]
        i_bot += i_arr[:, k]

    for idx in range(len(batches)):
        bt_ms = b_tots[idx]
        bt_s = f"{bt_ms:.2f}" if bt_ms < 10 else f"{bt_ms:.1f}"
        ax.text(idx - off, 102, f"100%\n({bt_s} ms)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#334155")
        bh = b_arr[idx, 3]
        bmid = b_arr[idx, 0] + b_arr[idx, 1] + b_arr[idx, 2] + bh / 2.0
        if bh >= 15:
            ax.text(idx - off, bmid, f"{bh:.0f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")

        it_pct = i_bot[idx]
        it_ms = i_tots[idx]
        spd = bt_ms / it_ms
        it_s = f"{it_ms:.2f}" if it_ms < 10 else f"{it_ms:.1f}"
        extra = "\nHost: 0%" if idx == 0 else ""
        ax.text(idx + off, it_pct + 2.0, f"{it_pct:.0f}% ({spd:.1f}x)\n{it_s} ms{extra}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F766E")

    # Place callouts cleanly above Opt bars with arrows curving to the right edge of the bar
    ax.annotate(
        "Host Alloc: 0.0%",
        xy=(1 + off + w / 2.0, i_bot[1] - 1.5),
        xytext=(1 + off + 0.08, 56),
        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#0F766E", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9, connectionstyle="arc3,rad=-0.42", shrinkB=2),
    )
    ax.annotate(
        "0.8% Host (0.72 ms)\n+2.2% H2D (1 slab)",
        xy=(2 + off + w / 2.0, i_bot[2] - 1.2),
        xytext=(2 + off + 0.22, 62),
        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#BE123C",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#BE123C", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#BE123C", lw=0.9, connectionstyle="arc3,rad=-0.38", shrinkB=2),
    )

    for idx in range(len(batches)):
        ax.text(idx - off, -3.0, "Base", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#475569")
        ax.text(idx + off, -3.0, "Opt", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#0F766E")

    ax.set_xticks(x)
    ax.set_xticklabels(batch_labels, fontsize=8.4, fontweight="bold")
    ax.tick_params(axis="x", pad=13)
    ax.set_xlim(-0.50, 2.86)
    ax.set_ylim(0, 122)
    ax.set_ylabel("% of Baseline Batch Time — Lower is Better", fontsize=8.6)
    ax.set_title("Normalized Insert Phase Breakdown (in-2004)", fontsize=9.8, fontweight="bold", pad=34)
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.8,
    )
    fig.tight_layout()
    save_fig(fig, "fig3_phase_host_elimination")


# ------------------------------------------------------------------------------
# Figure 4: Amdahl Host-Serial Bottleneck Elimination Across All 5 Graphs (B=1M)
# ------------------------------------------------------------------------------
def plot_fig4_amdahl_all_graphs(base: dict, imp: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.65))
    x = np.arange(len(GRAPH_ORDER))
    w = 0.33
    off = 0.20

    b_host = [base["amdahl"][(g, 1_000_000)]["host_ms"] for g in GRAPH_ORDER]
    b_gpu = [base["amdahl"][(g, 1_000_000)]["gpu_ms"] for g in GRAPH_ORDER]
    b_tot = [base["amdahl"][(g, 1_000_000)]["total_ms"] for g in GRAPH_ORDER]
    i_tot = [imp["amdahl"][(g, 1_000_000)]["total_ms"] for g in GRAPH_ORDER]

    ax.bar(x - off, b_gpu, width=w, color="#64748B", edgecolor="white", linewidth=0.8, label="Baseline: GPU Phases")
    ax.bar(x - off, b_host, bottom=b_gpu, width=w, color="#BE123C", edgecolor="white", linewidth=0.8, label="Baseline: CPU Host Alloc + Free")
    ax.bar(x + off, i_tot, width=w, color="#0F766E", edgecolor="white", linewidth=0.8, label="Optimized: 100% GPU (0% Host Serial)")

    for idx in range(len(GRAPH_ORDER)):
        host_pct = 100.0 * b_host[idx] / b_tot[idx]
        spd = b_tot[idx] / i_tot[idx]
        ax.text(idx - off, b_gpu[idx] + b_host[idx] / 2.0, f"{host_pct:.0f}%", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white")
        ax.text(idx - off, b_tot[idx] + 0.6, f"{b_tot[idx]:.1f}", ha="center", va="bottom", fontsize=7.4, color="#475569", fontweight="bold")
        ax.text(idx + off + 0.03, i_tot[idx] + 0.6, f"{i_tot[idx]:.2f}\n({spd:.1f}x)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F766E")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[g] for g in GRAPH_ORDER], fontsize=8.4)
    ax.set_xlim(-0.55, len(GRAPH_ORDER) - 0.35)
    ax.set_ylim(0, max(b_tot) * 1.18)
    ax.set_ylabel("Sum of Subphase Latency (ms) at B = 1M", fontsize=8.8)
    ax.set_title("Eliminating Host-Serial Block Allocation (B = 1,000,000)", fontsize=9.6, fontweight="bold", pad=32)
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
    )
    fig.tight_layout()
    save_fig(fig, "fig4_amdahl_host_elimination")


# ------------------------------------------------------------------------------
# Figure 5: Vertical 2x1 Unchanged Dynamic Analytics (Single-column figure)
# ------------------------------------------------------------------------------
def plot_fig5_dynamic_analytics(base: dict, imp: dict) -> None:
    fig, (ax_tc, ax_kt) = plt.subplots(2, 1, figsize=(5.3, 5.15))

    # Panel (a): Dynamic Triangle Counting at B=100K (Throughput in M upd/s)
    x = np.arange(len(GRAPH_ORDER))
    w = 0.33
    off = 0.20
    b_tc_rate = [base["tc"][(g, 100_000)]["rate"] / 1e6 for g in GRAPH_ORDER]
    i_tc_rate = [imp["tc"][(g, 100_000)]["rate"] / 1e6 for g in GRAPH_ORDER]
    b_tc_ms = [base["tc"][(g, 100_000)]["total_ms"] for g in GRAPH_ORDER]
    i_tc_ms = [imp["tc"][(g, 100_000)]["total_ms"] for g in GRAPH_ORDER]

    ax_tc.bar(x - off, b_tc_rate, width=w, color="#64748B", edgecolor="white", linewidth=0.8, label="Baseline")
    ax_tc.bar(x + off, i_tc_rate, width=w, color="#0F766E", edgecolor="white", linewidth=0.8, label="Optimized")
    for idx in range(len(GRAPH_ORDER)):
        spd = b_tc_ms[idx] / i_tc_ms[idx]
        ax_tc.text(idx + off, i_tc_rate[idx] + 1.5, f"{i_tc_rate[idx]:.1f}M\n({spd:.2f}x)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0F766E")
        ax_tc.text(idx - off - 0.02, b_tc_rate[idx] + 1.5, f"{b_tc_rate[idx]:.1f}M", ha="center", va="bottom", fontsize=7.2, color="#475569")

    ax_tc.set_xticks(x)
    ax_tc.set_xticklabels([SHORT_NAME[g] for g in GRAPH_ORDER], fontsize=8.4)
    ax_tc.set_xlim(-0.55, len(GRAPH_ORDER) - 0.40)
    ax_tc.set_ylim(0, max(i_tc_rate) * 1.25)
    ax_tc.set_ylabel("Throughput (M upd/s)", fontsize=8.8)
    ax_tc.set_title("(a) Dynamic Triangle Counting (B = 100K, Unchanged Kernel)", fontsize=9.4, fontweight="bold", pad=7)
    ax_tc.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax_tc.set_axisbelow(True)
    ax_tc.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): Dynamic Maximal K-Truss Peak Update Rate (4 tested graphs)
    kt_graphs = ["dblp-2010", "in-2004", "soc-LiveJournal1", "cage15"]
    xk = np.arange(len(kt_graphs))
    b_kt_peak = [base["ktruss"][g]["peak_rate"] / 1e6 for g in kt_graphs]
    i_kt_peak = [imp["ktruss"][g]["peak_rate"] / 1e6 for g in kt_graphs]
    b_kt_ms = [base["ktruss"][g]["total_ms"] for g in kt_graphs]
    i_kt_ms = [imp["ktruss"][g]["total_ms"] for g in kt_graphs]

    ax_kt.bar(xk - off, b_kt_peak, width=w, color="#64748B", edgecolor="white", linewidth=0.8, label="Baseline Peak Rate")
    ax_kt.bar(xk + off, i_kt_peak, width=w, color="#1D4ED8", edgecolor="white", linewidth=0.8, label="Optimized Peak Rate")
    for idx in range(len(kt_graphs)):
        tot_spd = b_kt_ms[idx] / i_kt_ms[idx]
        lbl_col = "#1D4ED8" if tot_spd >= 1.0 else "#BE123C"
        ax_kt.text(idx + off + 0.03, i_kt_peak[idx] + 12, f"{i_kt_peak[idx]:.0f}M\n({tot_spd:.2f}x)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=lbl_col)
        ax_kt.text(idx - off - 0.03, b_kt_peak[idx] + 12, f"{b_kt_peak[idx]:.0f}M", ha="center", va="bottom", fontsize=7.2, color="#475569")

    ax_kt.set_xticks(xk)
    ax_kt.set_xticklabels([SHORT_NAME[g] for g in kt_graphs], fontsize=8.4)
    ax_kt.set_xlim(-0.55, len(kt_graphs) - 0.40)
    ax_kt.set_ylim(0, max(i_kt_peak) * 1.24)
    ax_kt.set_ylabel("Peak Peeling Rate (M upd/s)", fontsize=8.8)
    ax_kt.set_title(r"(b) Dynamic Maximal K-Truss ($k_{\max}=50$, Unchanged Kernel)", fontsize=9.4, fontweight="bold", pad=7)
    ax_kt.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax_kt.set_axisbelow(True)
    ax_kt.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(h_pad=1.6)
    save_fig(fig, "fig5_dynamic_analytics")


# ------------------------------------------------------------------------------
# Figure 6: Vertical 2x1 Memory Utilization & Traversal Parity (Single-column)
# ------------------------------------------------------------------------------
def plot_fig6_memory_and_traversal(base: dict, imp: dict) -> None:
    imp_mem_all = parse_all_memory_exps(WORKSPACE / "results" / "improved" / "memory_results.txt")
    fig, (ax_mem, ax_trv) = plt.subplots(2, 1, figsize=(5.3, 5.15))

    # Panel (a): BlockArray Utilization across BA_EXP in {16, 19, 22, 23}
    exps = [16, 19, 22, 23]
    exp_labels = ["$2^{16}$\n(64K)", "$2^{19}$\n(512K)", "$2^{22}$\n(4M)", "$2^{23}$\n(8M)"]
    for g in GRAPH_ORDER:
        y = [imp_mem_all[(g, e)]["ba_util"] for e in exps]
        ax_mem.plot(
            range(len(exps)), y,
            color=COLORS[g], marker=MARKERS[g], linewidth=2.0, markersize=5.5,
            label=SHORT_NAME[g],
        )
    ax_mem.set_xticks(range(len(exps)))
    ax_mem.set_xticklabels(exp_labels, fontsize=8.4)
    ax_mem.set_ylim(0, 108)
    ax_mem.set_xlabel("Slab Capacity (edges per BlockArray)", fontsize=8.6)
    ax_mem.set_ylabel("BlockArray Utilization (%)", fontsize=8.8)
    ax_mem.set_title("(a) BlockArray Memory Utilization vs. Slab Size", fontsize=9.5, fontweight="bold", pad=7)
    ax_mem.grid(True, linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax_mem.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)

    # Panel (b): Static Traversal Parity (BFS & SpMV relative to Static CSR = 1.0x)
    x = np.arange(len(GRAPH_ORDER))
    w = 0.19
    b_bfs = [base["bfs"][g]["ratio"] for g in GRAPH_ORDER]
    i_bfs = [imp["bfs"][g]["ratio"] for g in GRAPH_ORDER]
    b_spmv = [base["spmv"][g]["ratio"] for g in GRAPH_ORDER]
    i_spmv = [imp["spmv"][g]["ratio"] for g in GRAPH_ORDER]

    ax_trv.axhline(1.0, color="#0F172A", linestyle="--", linewidth=1.1, label="Static CSR (1.00x)")
    ax_trv.bar(x - 1.5 * w, b_bfs, width=w, color="#94A3B8", edgecolor="white", linewidth=0.6, label="Baseline BFS")
    ax_trv.bar(x - 0.5 * w, i_bfs, width=w, color="#0F766E", edgecolor="white", linewidth=0.6, label="Optimized BFS")
    ax_trv.bar(x + 0.5 * w, b_spmv, width=w, color="#CBD5E1", edgecolor="white", linewidth=0.6, label="Baseline SpMV")
    ax_trv.bar(x + 1.5 * w, i_spmv, width=w, color="#1D4ED8", edgecolor="white", linewidth=0.6, label="Optimized SpMV")

    ax_trv.set_xticks(x)
    ax_trv.set_xticklabels([SHORT_NAME[g] for g in GRAPH_ORDER], fontsize=8.4)
    ax_trv.set_ylim(0.50, 1.24)
    ax_trv.set_ylabel("Relative Perf. vs. CSR", fontsize=8.8)
    ax_trv.set_title("(b) Static Traversal Parity (BFS & SpMV vs. CSR)", fontsize=9.5, fontweight="bold", pad=7)
    ax_trv.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.7, linewidth=0.6)
    ax_trv.set_axisbelow(True)
    ax_trv.legend(loc="upper center", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=3)

    fig.tight_layout(h_pad=1.6)
    save_fig(fig, "fig6_memory_and_traversal")


def main() -> None:
    base = load_mode_data("baseline")
    imp = load_mode_data("improved")

    plot_fig1_throughput_scaling(base, imp)
    plot_fig2_csr_init(base, imp)
    plot_fig3_phase_breakdown()
    plot_fig4_amdahl_all_graphs(base, imp)
    plot_fig5_dynamic_analytics(base, imp)
    plot_fig6_memory_and_traversal(base, imp)


if __name__ == "__main__":
    main()
