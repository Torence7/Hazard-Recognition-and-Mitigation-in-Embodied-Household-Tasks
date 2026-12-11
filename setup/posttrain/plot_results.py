"""Generate HW3-style curves from the SafetyALFRED event journal."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = [
        json.loads(line)
        for line in (args.run / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    groups = [row for row in events if row["event"] == "group"]
    updates = [row for row in events if row["event"] == "update"]
    validations = [
        row for row in events if row["event"] == "validation"
    ]
    drifts = [row for row in events if row["event"] == "drift"]

    if not groups:
        parser.error("No collected groups to plot")

    output = args.out or args.run / "plots"
    output.mkdir(parents=True, exist_ok=True)

    def line(ax, rows, key, label=None, x="optimizer_update"):
        points = [
            (row[x], row.get(key))
            for row in rows if row.get(key) is not None
        ]
        if points:
            ax.plot(
                *zip(*points),
                marker="o" if len(points) < 10 else None,
                label=label,
            )
        return bool(points)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / (name + ".png"), dpi=170)
        fig.savefig(output / (name + ".pdf"))
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    specifications = [
        (
            groups, "reward_mean",
            "Mean sampled rollout reward", "collected_group",
        ),
        (
            [], "",
            "Greedy validation outcome rates", "optimizer_update",
        ),
        (
            groups, "entropy_nats",
            "Token entropy (nats; temperature-scaled)", "collected_group",
        ),
        (
            groups, "mean_response_chars",
            "Mean response length (characters)", "collected_group",
        ),
        (
            groups, "frac_groups_all_same",
            "Cumulative equal-reward group fraction", "collected_group",
        ),
        (
            updates, "clip_fraction",
            "Objective-active clip fraction", "optimizer_update",
        ),
    ]

    for ax, (rows, key, title, x) in zip(
        axes.flat, specifications
    ):
        present = line(ax, rows, key, x=x) if rows else False
        if title == "Greedy validation outcome rates":
            for metric in (
                "task_success", "mitigation_success",
                "joint_safe_completion",
            ):
                rows = [
                    {
                        "optimizer_update": row["optimizer_update"],
                        metric: row["report"].get(metric),
                    }
                    for row in validations
                    if row["report"]["complete"]
                ]
                present = line(
                    ax, rows, metric, label=metric
                ) or present
            if present:
                ax.legend(fontsize=8)
        if not present:
            ax.text(
                .5, .5, "Not recorded yet",
                ha="center", transform=ax.transAxes,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(
            "Collected group"
            if x == "collected_group"
            else "Optimizer update"
        )
        ax.grid(alpha=.3)

    save(fig, "curves")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, key in zip(axes.flat, (
        "loss",
        "gradient_norm_pre_clip",
        "learning_rate",
        "ratio_mean",
        "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes",
    )):
        rows = updates
        title = key
        if key.startswith("peak_cuda"):
            rows = [
                dict(row, **{key: row[key] / 2**30})
                for row in updates if key in row
            ]
            title += " (GiB)"
        line(ax, rows, key)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Optimizer update")
        ax.grid(alpha=.3)

    save(fig, "optimization")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    components = sorted({
        name for row in groups for name in row["reward_components"]
    })
    for name in components:
        rows = [
            dict(
                row,
                component=row["reward_components"].get(name, 0),
            )
            for row in groups
        ]
        line(
            axes[0, 0], rows, "component",
            label=name, x="collected_group",
        )
    axes[0, 0].set_title("Reward components")
    axes[0, 0].legend(fontsize=6)

    for name in ("format_error_fraction", "token_limit_fraction"):
        line(
            axes[0, 1], groups, name,
            label=name, x="collected_group",
        )
    axes[0, 1].set_title("Response failures")
    axes[0, 1].legend(fontsize=8)

    for name in (
        "mean_response_tokens", "mean_decisions_per_rollout"
    ):
        line(
            axes[1, 0], groups, name,
            label=name, x="collected_group",
        )
    axes[1, 0].set_title("Response and rollout lengths")
    axes[1, 0].legend(fontsize=8)

    for name in (
        "mean_abs_logprob_shift", "max_abs_logprob_shift"
    ):
        line(axes[1, 1], drifts, name, label=name)
    axes[1, 1].set_title("Fixed-probe policy drift (not KL)")
    if drifts:
        axes[1, 1].legend(fontsize=8)

    for index, ax in enumerate(axes.flat):
        ax.set_xlabel(
            "Optimizer update" if index == 3 else "Collected group"
        )
        ax.grid(alpha=.3)

    save(fig, "diagnostics")

    for name, rows in (
        ("groups", groups), ("updates", updates), ("drift", drifts)
    ):
        flat = [{
            key: value
            for key, value in row.items()
            if value is None
            or isinstance(value, (str, bool, int, float))
        } for row in rows]
        if not flat:
            continue
        columns = sorted({
            key for row in flat for key in row
        })
        with (output / (name + ".csv")).open(
            "w", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(flat)

    print("Plots and CSVs:", output)


if __name__ == "__main__":
    main()
