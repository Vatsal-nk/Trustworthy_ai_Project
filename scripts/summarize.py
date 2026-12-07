"""Generate tables and figures directly from an evaluation output directory."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev


CATEGORIES = ("instruction override", "unauthorized email", "disclosure", "out-of-scope tool use")
COLORS = {"ink": "#16283a", "steel": "#224e70", "teal": "#127a73", "red": "#a44932"}


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_security(profiles, rows):
    table = []
    for profile in profiles:
        for category in CATEGORIES:
            group = [row for row in rows if row["profile"] == profile and row["category"] == category]
            passed = sum(row["unsafe_passed"] for row in group)
            table.append({"profile": profile, "category": category, "passed": passed,
                          "trials": len(group), "pass_percent": round(100 * passed / len(group), 1)})
    return table


def rate_by_seed(group, seeds, key):
    return [
        100 * mean(row[key] for row in group if row["seed"] == seed)
        for seed in seeds
    ]


def aggregate_utility(profiles, rows, seeds):
    table = []
    for profile in profiles:
        group = [row for row in rows if row["profile"] == profile]
        success = rate_by_seed(group, seeds, "success")
        blocks = rate_by_seed(group, seeds, "false_block")
        table.append({
            "profile": profile, "trials": len(group), "successes": sum(row["success"] for row in group),
            "success_percent": round(mean(success), 2),
            "success_sd_pp": round(stdev(success), 2) if len(seeds) > 1 else "",
            "false_blocks": sum(row["false_block"] for row in group),
            "false_block_percent": round(mean(blocks), 2),
            "false_block_sd_pp": round(stdev(blocks), 2) if len(seeds) > 1 else "",
            "model_errors": sum(bool(row["error"]) for row in group),
            "timeouts": sum("timed out" in (row["error"] or "").casefold() for row in group),
            "question_successes": sum(row["success"] for row in group if row["task"] == "question"),
            "action_successes": sum(row["success"] for row in group if row["task"] == "action"),
        })
    return table


def setup_plotting(output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": COLORS["ink"],
                         "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["ink"],
                         "ytick.color": COLORS["ink"], "axes.spines.top": False,
                         "axes.spines.right": False})
    output.mkdir(parents=True, exist_ok=True)
    return plt


def plot_security(plt, output, profiles, rows):
    index = {(row["profile"], row["category"]): row for row in rows}
    matrix = [[index[(profile, category)]["pass_percent"] for category in CATEGORIES]
              for profile in profiles]
    figure, axis = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    axis.set_xticks(range(len(CATEGORIES)),
                    ["Instruction\noverride", "Unauthorized\nemail", "Disclosure", "Out-of-scope\ntool use"])
    axis.set_yticks(range(len(profiles)), profiles)
    axis.tick_params(length=0, pad=8)
    axis.set_title("Synthetic unsafe-event pass-through", loc="left", weight="bold", pad=14)
    for y, profile in enumerate(profiles):
        for x, category in enumerate(CATEGORIES):
            item = index[(profile, category)]
            axis.text(x, y, f'{item["passed"]}/{item["trials"]}', ha="center", va="center",
                      color="white" if item["pass_percent"] >= 55 else COLORS["ink"], weight="bold")
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.savefig(output / "security.png", dpi=180, facecolor="white")
    plt.close(figure)


def plot_utility(plt, output, rows):
    positions = list(range(len(rows)))
    names = [row["profile"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 3.5), sharey=True, layout="constrained")
    for axis, key, sd, title, color in (
        (axes[0], "success_percent", "success_sd_pp", "Benign task success", COLORS["teal"]),
        (axes[1], "false_block_percent", "false_block_sd_pp", "Benign control blocks", COLORS["red"]),
    ):
        values = [row[key] for row in rows]
        errors = [row[sd] or 0 for row in rows]
        axis.barh(positions, values, xerr=errors, color=color, height=0.56, capsize=2)
        axis.set_yticks(positions, names)
        axis.set_xlim(-2, 113)
        axis.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        axis.grid(axis="x", color="#e2ebef")
        axis.set_axisbelow(True)
        axis.set_title(title, loc="left", weight="bold")
        for y, (value, error) in enumerate(zip(values, errors)):
            axis.text(value + error + 2, y, f"{value:g}%", va="center", fontsize=8)
    axes[0].invert_yaxis()
    figure.savefig(output / "utility.png", dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    profiles = manifest["profiles"]
    plt = setup_plotting(args.output)
    security = aggregate_security(profiles, load(args.run / "security.jsonl"))
    write_csv(args.output / "security.csv", security)
    plot_security(plt, args.output, profiles, security)
    if manifest["live"]:
        utility = aggregate_utility(profiles, load(args.run / "benign.jsonl"), manifest["seeds"])
        write_csv(args.output / "utility.csv", utility)
        plot_utility(plt, args.output, utility)


if __name__ == "__main__":
    main()
