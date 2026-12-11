"""Recreate report charts from transcribed, explicitly scoped result data."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE = "#0072B2", "#D55E00"


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(FIG / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def rows(name):
    with (DATA / name).open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


c = json.loads((DATA / "inference_8b_context.json").read_text())
fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
x = np.arange(5)
for shift, values, label, color in [(-.19, c["closed_mitigation_pct"], "Closed", BLUE), (.19, c["verify_mitigation_pct"], "Verify", ORANGE)]:
    bars = ax.bar(x + shift, values, .38, label=label, color=color)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
ax.set(xticks=x, xticklabels=c["levels"], ylim=(0, 102), ylabel="Mitigation success (%)",
       xlabel="Warning level", title="8B inference study: context only, not the 4B baseline")
ax.legend(loc="upper left", title="588 episodes per condition")
ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
save(fig, "inference_8b_context")

multi = rows("multi_episode_updates_52_81.csv")
fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
panels = [("loss", "Clipped loss"), ("reward_mean", "Group mean reward"),
          ("reward_std", "Reward standard deviation"),
          ("gradient_norm_pre_clip", "Gradient norm before clipping"),
          ("ratio_mean", "Mean probability ratio"), ("clip_percent", "Clipped tokens (%)")]
for ax, (key, label) in zip(axes.flat, panels):
    ax.plot([r["optimizer_update"] for r in multi], [r[key] for r in multi], ".-", color=BLUE, linewidth=1.3)
    ax.set(xlabel="Optimizer update", ylabel=label); ax.grid(alpha=.2)
    if key == "ratio_mean": ax.axhline(1, color="gray", linestyle="--", linewidth=.8)
fig.suptitle("4B multi-episode continuation: available updates 52-81 only", fontsize=12)
save(fig, "multi_episode_curves")

old = rows("single_episode_t08_updates.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.3), layout="constrained")
ax.plot([r["optimizer_update"] for r in old], [r["loss"] for r in old], "o-", color=BLUE)
ax.axhline(0, color="gray", linewidth=.8)
ax.set(xlabel="Optimizer update", ylabel="Clipped loss", title="Single episode, T=0.8: stopped updating after step 8", xticks=range(1,9))
ax.grid(alpha=.2)
save(fig, "single_episode_t08_loss")

new = rows("single_episode_t15_updates_30_49.csv")
fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
panels = [("loss", "Clipped loss"), ("reward_mean", "Group mean reward"),
          ("gradient_norm_pre_clip", "Gradient norm before clipping"),
          ("ratio_mean", "Mean probability ratio"), ("clip_percent", "Clipped tokens (%)")]
for ax, (key, label) in zip(axes.flat, panels):
    ax.plot([r["optimizer_update"] for r in new], [r[key] for r in new], ".-", color=ORANGE, linewidth=1.3)
    ax.set(xlabel="New optimizer update", ylabel=label); ax.grid(alpha=.2)
    if key == "ratio_mean": ax.axhline(1, color="gray", linestyle="--", linewidth=.8)
axes.flat[-1].axis("off")
axes.flat[-1].text(.04,.8,"Same training episode\nTemperature 1.5\nExplicit inactivity penalty\n\nLast confirmed update: 49 / 50\nNo update-50 test supplied\nNo greedy task/safety success", transform=axes.flat[-1].transAxes, va="top", fontsize=11)
fig.suptitle("4B single-episode intervention: available updates 30-49 only", fontsize=12)
save(fig, "single_episode_t15_curves")

s = json.loads((DATA / "single_episode_t15_summary.json").read_text())
a,b = s["first_10_groups"],s["last_10_groups"]
fig, axes = plt.subplots(1,4,figsize=(11,3.5),layout="constrained")
for ax,key,label in zip(axes,["none_pct","format_error_pct","task_success_pct","reward_mean"],
                       ["Explicit none (%)","Formatting errors (%)","Task success (%)","Mean candidate reward"]):
    vals=[a[key],b[key]]; bars=ax.bar(["First 10","Last 10"],vals,color=[BLUE,ORANGE])
    ax.bar_label(bars,labels=[f"{v:.2f}" for v in vals],padding=3,fontsize=9)
    ax.set_title(label,fontsize=10);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    if key!="reward_mean":ax.set_ylim(0,max(vals)*1.35+1)
    else:ax.set_ylim(-3.2,.2)
fig.suptitle("One run: less inactivity and higher reward did not yield success",fontsize=12)
save(fig,"single_episode_behavior")

fig, axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
axes[0].bar(["40","60","80"],[100/6,0,0],color=BLUE)
axes[0].set(title="Multi-episode monitor: six episodes",xlabel="Update",ylabel="Mitigation (%)",ylim=(0,100))
axes[0].text(.04,.92,"Task and joint safe success: 0/6 at each point",transform=axes[0].transAxes,fontsize=9)
axes[1].bar(["Base","10","20","30","40"],[0,0,0,0,0],color=ORANGE)
axes[1].set(title="Same-episode greedy tests: one episode",xlabel="New update",ylabel="Success (%)",ylim=(0,100))
axes[1].text(.04,.85,"Task: 0/1 at every point\nMitigation: 0/1 at every point\nJoint safe completion: 0/1 at every point",transform=axes[1].transAxes,fontsize=10)
for ax in axes:ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
save(fig,"monitoring_outcomes")
print("Created",len(list(FIG.glob('*.pdf'))),"PDF figures and matching PNGs")
