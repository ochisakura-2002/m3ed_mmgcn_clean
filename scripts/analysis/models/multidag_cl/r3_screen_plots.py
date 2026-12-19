"""Redraw R3 figures from extracted analysis.json and updates.json."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path

FIGURES = {
    "accuracy": "Fit/Dev 准确率",
    "weighted_f1": "Fit/Dev 加权 F1",
    "loss": "Fit/Dev 硬标签交叉熵",
    "training_objective": "三条独立轨迹的训练目标",
    "paired_migration": "Best 检查点的配对错误迁移",
    "reliability": "Best 检查点的 Dev 可靠性曲线",
}
README = """# MERC_R3_SCREEN_001

本包记录 Protocol A 的 seed2026 探索性首筛。Test 保持 HOLD。
轨迹只有 L0、Full 和 Base。Raw 和 EMA 使用同一条 L0 更新账本，各自按
Dev 加权 F1、较低硬标签交叉熵、较早 epoch 的顺序选择 Best。

运行 `python -B r3_screen_plots.py .` 可用分析表和更新账本重绘 PNG 与 SVG。
添加 `--output-dir redraw` 可将重绘图件导出到独立目录。
训练目标按每轮有效目标数加权汇总。图中实心点标示各臂独立选择的 Best。
配对图的恢复与损害分别对应对照错候选对与对照对候选错。
可靠性图省略空置信度箱，虚线表示理想校准。

`dev_predictions.json` 保存八个端点的逐话语 logits 和 probabilities。
`confusion.json` 保存原始及归一化混淆矩阵与逐类指标。
`state.json` 是归档时的现场快照。最终发布状态由批次工作区保存。

Dev 对话 bootstrap 使用同一组 10,000 次 PCG64 抽样。区间描述当前 seed
和 Dev 对话抽样的不确定性。Dev 用于开发，且 Train 与 Dev 存在演员交集。
因果认证覆盖给定特征到 logits。上游特征提取和实时可见性尚未认证。
"""


def index():
    return {f"{stem}.{ext}": title for stem, title in FIGURES.items() for ext in ("png", "svg")}


def calibration_points(rows, targets):
    counts = [row["support"] for row in rows]
    if targets < 1 or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != targets:
        raise ValueError("calibration support differs from the Dev endpoint population")
    points = [(row["mean_probability"], row["observed_rate"]) for row in rows if row["support"]]
    if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for point in points for v in point):
        raise ValueError("calibration point is outside [0, 1]")
    return tuple(zip(*points))


def render(summary, ledgers, directory):
    directory = directory.absolute()
    cache = directory / ".mpl"
    if cache.resolve() != cache.absolute():
        raise ValueError("unexpected plot cache alias")
    prior = os.environ.get("MPLCONFIGDIR")
    os.environ["MPLCONFIGDIR"] = str(cache)
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
            panels(summary, ledgers, directory, plt)
    finally:
        if prior is None:
            os.environ.pop("MPLCONFIGDIR", None)
        else:
            os.environ["MPLCONFIGDIR"] = prior
    return index()


def panels(summary, ledgers, directory, plt):
    labels = summary["labels"]
    arms = ("l0", "ema", "full", "base")
    colors = dict(zip(arms, ("#34445c", "#8256a3", "#b16938", "#147c77")))
    curve_names = {"accuracy": "Accuracy (%)", "weighted_f1": "Weighted F1 (%)", "loss": "Hard CE"}
    calibration = {}
    for arm in arms:
        endpoint = summary["endpoints"][arm]["Best"]
        calibration[arm] = calibration_points(endpoint["calibration"], endpoint["metrics"]["valid_target_count"])

    def save(figure, stem):
        for ext in ("png", "svg"):
            path = directory / f"{stem}.{ext}"
            if path.resolve() != path.absolute():
                raise ValueError("unexpected plot path alias")
            figure.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(figure)

    for metric, ylabel in curve_names.items():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
        factor = 1 if metric == "loss" else 100
        for split, ax in zip(("fit", "dev"), axes):
            for arm in arms:
                rows = summary["trajectories"][arm]
                ax.plot([r["epoch"] for r in rows], [r[split][metric] * factor for r in rows],
                        label=labels[arm], color=colors[arm])
                if split == "dev":
                    best = next(r for r in rows if r["best"])
                    ax.scatter(best["epoch"], best[split][metric] * factor, color=colors[arm], zorder=3)
            ax.set(title=split.capitalize(), xlabel="Epoch")
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False)
        save(fig, metric)

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for arm in ("l0", "full", "base"):
        rows = ledgers[arm]["rows"]
        end = 0
        means = []
        for commit in ledgers[arm]["commits"]:
            interval = rows[end:commit["step"]]
            means.append(sum(r["objective"] * r["valid_targets"] for r in interval) /
                         sum(r["valid_targets"] for r in interval))
            end = commit["step"]
        ax.plot(range(1, len(means) + 1), means, color=colors[arm], label="L0" if arm == "l0" else labels[arm])
    ax.set(xlabel="Epoch", ylabel="Update objective")
    ax.legend(frameon=False)
    save(fig, "training_objective")

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    comparisons = summary["comparisons"]
    names = [f"{labels[r['candidate']]} − {labels[r['control']]}" for r in comparisons]
    ax.barh(names, [r["endpoints"]["Best"]["R"] for r in comparisons], color="#147c77", label="Rescues")
    ax.barh(names, [-r["endpoints"]["Best"]["D"] for r in comparisons], color="#b16938", label="Damages")
    ax.axvline(0, color="#34445c", linewidth=1)
    ax.set(xlabel="Dev utterances", title="Best checkpoints")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    save(fig, "paired_migration")

    fig, ax = plt.subplots(figsize=(5.2, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#989da6")
    for arm in arms:
        confidence, observed = calibration[arm]
        ax.plot(confidence, observed, "o-", label=labels[arm], color=colors[arm])
    ax.set(xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    save(fig, "reliability")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing analysis.json and updates.json")
    parser.add_argument("--output-dir", type=Path, help="write figures to this directory")
    args = parser.parse_args(argv)
    source = args.directory.resolve()
    output = (args.output_dir or source).absolute()
    if output.resolve() != output:
        parser.error("output directory uses an alias")
    output.mkdir(parents=True, exist_ok=True)
    summary, ledgers = [json.loads((source / name).read_text(encoding="utf-8"))
                        for name in ("analysis.json", "updates.json")]
    render(summary, ledgers, output)


if __name__ == "__main__":
    main()
