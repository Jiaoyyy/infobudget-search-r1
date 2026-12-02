"""汇总 Search-R1 7 组消融评测结果并生成高清 Pareto 与单/多跳分化对比图。

用法（仓库根目录）：
    uv run python experiments/search-r1/analyse_ablation.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from reward import extract_answer, max_token_f1


BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "eval_result"
IMG_DIR = BASE_DIR / "images"

SINGLE_HOP = {"nq", "popqa", "triviaqa"}
MULTI_HOP = {"2wikimultihopqa", "bamboogle", "hotpotqa", "musique"}

EXPERIMENTS: list[tuple[str, str, str, str]] = [
    ("Base", "eval_results_base_deepseek.jsonl", "#64748b", "o"),
    ("Vanilla (S15)", "eval_results_vanilla_step15_deepseek.jsonl", "#94a3b8", "s"),
    ("Vanilla (S20)", "eval_results_vanilla_step20_deepseek.jsonl", "#dc2626", "X"),
    ("Linear λ=0.08 (S20)", "eval_results_costaware_step20_deepseek.jsonl", "#f59e0b", "D"),
    ("Budget (S20)", "eval_results_budgetaware_step20_deepseek.jsonl", "#0ea5e9", "^"),
    ("InfoBudget (S20)", "eval_results_infobudget_step20_deepseek.jsonl", "#16a34a", "*"),
    ("InfoBudget (S30)", "eval_results_infobudget_step30_deepseek.jsonl", "#6366f1", "P"),
]


def load_metrics(filename: str) -> dict[str, Any]:
    path = EVAL_DIR / filename
    trajs: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            if obj.get("type") == "trajectory":
                trajs.append(obj)
            elif obj.get("type") == "summary":
                summary = obj
    if summary is None or not trajs:
        raise ValueError(f"评测文件缺少 trajectory 或 summary: {path}")

    for t in trajs:
        ans = extract_answer(t["final_text"])
        t["f1"] = (1.0 if t["exact_match"] else max_token_f1(ans, t["answers"])) if ans else 0.0

    m = summary["metrics"]
    sh = [t for t in trajs if t["data_source"] in SINGLE_HOP]
    mh = [t for t in trajs if t["data_source"] in MULTI_HOP]
    total_searches = sum(t["search_calls"] for t in trajs)
    hit4 = sum(1 for t in trajs if t["search_calls"] >= 4)

    return {
        "n": len(trajs),
        "em": m["em/macro"] * 100.0,
        "correct": sum(1 for t in trajs if t["exact_match"]),
        "f1": sum(t["f1"] for t in trajs) / len(trajs) * 100.0,
        "format": m["format/rate"] * 100.0,
        "avg_search": m["rollout/search_calls"],
        "total_searches": total_searches,
        "hit4_rate": hit4 / len(trajs) * 100.0,
        "sh_em": sum(t["exact_match"] for t in sh) / len(sh) * 100.0,
        "sh_f1": sum(t["f1"] for t in sh) / len(sh) * 100.0,
        "sh_search": sum(t["search_calls"] for t in sh) / len(sh),
        "mh_em": sum(t["exact_match"] for t in mh) / len(mh) * 100.0,
        "mh_f1": sum(t["f1"] for t in mh) / len(mh) * 100.0,
        "mh_search": sum(t["search_calls"] for t in mh) / len(mh),
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
        }
    )


def plot_pareto(records: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    offsets_em = {
        "Base": (10, -14),
        "Vanilla (S15)": (10, -4),
        "Vanilla (S20)": (-105, 10),
        "Linear λ=0.08 (S20)": (10, -14),
        "Budget (S20)": (10, -4),
        "InfoBudget (S20)": (12, -2),
        "InfoBudget (S30)": (10, -14),
    }
    offsets_f1 = {
        "Base": (10, -14),
        "Vanilla (S15)": (10, -12),
        "Vanilla (S20)": (-105, 10),
        "Linear λ=0.08 (S20)": (10, -12),
        "Budget (S20)": (10, -12),
        "InfoBudget (S20)": (12, -2),
        "InfoBudget (S30)": (10, 6),
    }

    configs = [
        (axes[0], "em", "Macro EM (%)", "Accuracy vs. Search Cost (Macro EM)", offsets_em, (10, 54)),
        (axes[1], "f1", "Token-F1 (%)", "Accuracy vs. Search Cost (Token-F1)", offsets_f1, (12, 58)),
    ]

    for ax, metric_key, ylabel, title, offsets, ylim in configs:
        # 标注左上角“高准确率 + 低搜索成本”理想区域
        ax.axvspan(0.8, 1.85, ymin=0.68, ymax=1.0, color="#dcfce7", alpha=0.45, zorder=0)
        ax.text(
            0.88,
            ylim[1] - 2.3,
            "Pareto-Optimal Zone\n(Higher Accuracy, Lower Cost)",
            fontsize=8.5,
            color="#166534",
            fontweight="bold",
            va="top",
        )

        # 用虚线串联关键演进路径：Base -> Vanilla S20 -> Linear -> Budget -> InfoBudget S20
        path_names = ["Base", "Vanilla (S20)", "Linear λ=0.08 (S20)", "Budget (S20)", "InfoBudget (S20)"]
        by_name = {r["name"]: r for r in records}
        px = [by_name[n]["avg_search"] for n in path_names]
        py = [by_name[n][metric_key] for n in path_names]
        ax.plot(px, py, linestyle=":", color="#94a3b8", linewidth=1.2, zorder=1)

        for r in records:
            is_best = r["name"] == "InfoBudget (S20)"
            size = 240 if is_best else 105
            ax.scatter(
                r["avg_search"],
                r[metric_key],
                s=size,
                c=r["color"],
                marker=r["marker"],
                edgecolors="white",
                linewidths=1.2,
                zorder=4 if is_best else 3,
            )
            dx, dy = offsets[r["name"]]
            label_text = f"{r['name']}\n({r[metric_key]:.1f}%, {r['avg_search']:.2f})"
            ax.annotate(
                label_text,
                (r["avg_search"], r[metric_key]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3,
                fontweight="bold" if is_best else "normal",
                color="#14532d" if is_best else ("#991b1b" if r["name"] == "Vanilla (S20)" else "#1e293b"),
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")
        ax.set_xlabel("Average Search Calls per Question (Lower is Cheaper)", fontsize=9.8, color="#334155")
        ax.set_ylabel(ylabel, fontsize=9.8, color="#334155")
        ax.set_xlim(0.75, 4.15)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "InfoBudget-Search-R1 Ablation: Accuracy vs. Search Efficiency (70-Q DeepSeek Dev Set)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_hop_breakdown(records: list[dict[str, Any]], output_path: Path) -> None:
    # 聚焦最核心的 5 组演进模型，柱状图更干净易读
    focus = ["Base", "Vanilla (S20)", "Linear λ=0.08 (S20)", "Budget (S20)", "InfoBudget (S20)"]
    by_name = {r["name"]: r for r in records}
    selected = [by_name[n] for n in focus]

    labels = ["Base", "Vanilla\n(S20)", "Linear λ=0.08\n(S20)", "Budget\n(S20)", "InfoBudget\n(S20)"]
    x = np.arange(len(selected))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # 左图：单跳 vs 多跳平均搜索次数
    sh_sc = [r["sh_search"] for r in selected]
    mh_sc = [r["mh_search"] for r in selected]
    b1 = axes[0].bar(x - width / 2, sh_sc, width, label="Single-hop (30Q)", color="#38bdf8", edgecolor="white")
    b2 = axes[0].bar(x + width / 2, mh_sc, width, label="Multi-hop (40Q)", color="#1d4ed8", edgecolor="white")
    axes[0].axhline(2.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7, label="Budget Threshold (2)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.06,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1e293b",
            )
    axes[0].set_title("Adaptive Search Allocation (Single-hop vs. Multi-hop)", fontsize=11.2, fontweight="bold", pad=10)
    axes[0].set_ylabel("Average Search Calls per Question", fontsize=9.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, 4.45)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # 右图：单跳 vs 多跳 EM (%)
    sh_em = [r["sh_em"] for r in selected]
    mh_em = [r["mh_em"] for r in selected]
    b3 = axes[1].bar(x - width / 2, sh_em, width, label="Single-hop EM (%)", color="#4ade80", edgecolor="white")
    b4 = axes[1].bar(x + width / 2, mh_em, width, label="Multi-hop EM (%)", color="#15803d", edgecolor="white")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1e293b",
            )
    axes[1].set_title("Accuracy Breakdown by Task Complexity (EM %)", fontsize=11.2, fontweight="bold", pad=10)
    axes[1].set_ylabel("Exact Match (%)", fontsize=9.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0, 66)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(
        "Single-hop vs. Multi-hop Differentiation Across Reward Designs",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def print_markdown_table(records: list[dict[str, Any]]) -> None:
    print("| 模型版本 | Macro EM | Token-F1 | 单跳 EM / 均搜 | 多跳 EM / 均搜 | 格式率 | 总搜索数 (均搜) | 搜满4次比例 |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in records:
        print(
            f"| {r['name']} | {r['em']:.2f}% ({r['correct']}/{r['n']}) | {r['f1']:.2f}% | "
            f"{r['sh_em']:.1f}% / {r['sh_search']:.2f} | {r['mh_em']:.1f}% / {r['mh_search']:.2f} | "
            f"{r['format']:.2f}% | {r['total_searches']} ({r['avg_search']:.2f}) | {r['hit4_rate']:.1f}% |"
        )


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for name, fn, color, marker in EXPERIMENTS:
        m = load_metrics(fn)
        m.update({"name": name, "color": color, "marker": marker})
        records.append(m)

    print_markdown_table(records)
    setup_style()
    pareto_path = IMG_DIR / "ablation_pareto.png"
    hop_path = IMG_DIR / "ablation_hop_breakdown.png"
    plot_pareto(records, pareto_path)
    plot_hop_breakdown(records, hop_path)
    print(f"\nSaved: {pareto_path}")
    print(f"Saved: {hop_path}")


if __name__ == "__main__":
    main()
