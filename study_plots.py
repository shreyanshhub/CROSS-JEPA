"""Vector figures for the class, prediction, ablation and recovery experiments."""

from verify import *
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9faeba",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "text.color": "#18364F",
        "xtick.color": "#18364F",
        "ytick.color": "#18364F",
    }
)
teal, red, blue, grey = "#006D68", "#AD4628", "#315F97", "#9BA9B6"
names = ["Tiny ImageNet", "Food-101", "SUN397"]
pdf = PdfPages("evidence/study.pdf", metadata={"CreationDate": None})


def start(h):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.25, h), layout=None if h == 2.5 else "constrained"
    )
    for ax, t in zip(axes, names):
        ax.set_title(t, loc="left", fontsize=10, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e6ea", lw=0.6)
    return fig, axes


def finish(fig):
    if (
        hasattr(fig.get_layout_engine(), "set")
        and "Constrained" in type(fig.get_layout_engine()).__name__
    ):
        fig.get_layout_engine().set(w_pad=0.05, h_pad=0.04)
    pdf.savefig(fig)
    plt.close(fig)


fig, axes = start(2.5)
for ax, d in zip(axes, ds):
    for i, m in enumerate(["retain_ft", "salun", "scrub", "scar", "cross"]):
        if (d, m) not in extra:
            continue
        x = np.arange(1, 11)
        y = [a["fresh_ERB"] for a in extra[d, m]]
        if m == "cross":
            best = np.max(
                [
                    [a["fresh_ERB"] for a in extra[d, k]]
                    for k in plan["methods"][:4]
                    if (d, k) in extra
                ],
                0,
            )
            ax.vlines(x, best, y, color="#99bab9", lw=1, zorder=0)
        ax.scatter(
            x,
            y,
            c=[grey, red, blue, "#996695", teal][i],
            marker=["x", "+", "s", "^", "o"][i],
            s=22 if i == 4 else 14,
            label=["Retain FT", "SalUn", "SCRUB", "SCAR", "CROSS-JEPA"][i],
        )
    ax.set(xticks=x, ylim=(0, 101), yticks=range(0, 101, 20))
axes[0].set_ylabel("Fresh ERB")
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.89, wspace=0.23)
axes[1].legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=5,
    frameon=False,
    columnspacing=0.9,
    handletextpad=0.1,
    fontsize=8,
)
finish(fig)
fig, axes = start(2.28)
for ax, d in zip(axes, ds):
    for j, m in enumerate(["source", "cross"]):
        a = main[d, m]
        for k, g in enumerate(["forget", "retain"]):
            x = np.array([0, 1]) + 2.65 * k
            y = [a[g + "_" + t + "_cos"] for t in ["source", "edited"]]
            ax.plot(
                x,
                y,
                "o-",
                ms=5,
                color=[grey, teal][j],
                label=["No edit", "CROSS-JEPA"][j] if k == 0 else None,
            )
    ax.set(
        xticks=[0, 1, 2.65, 3.65],
        xticklabels=["Src", "Own", "Src", "Own"],
        ylim=(0.39, 0.81),
        yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
        xlim=(-0.45, 4.1),
    )
    for x, l in [(0.5, "Forget"), (3.15, "Retain")]:
        ax.text(x, 0.405, l, ha="center", fontsize=8)
axes[0].set_ylabel("Token cosine")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
finish(fig)
fig, ax = plt.subplots(figsize=(7.25, 2.96), layout="constrained")
ax.axvline(0, color=grey, lw=1)
for i, r in enumerate(diff):
    color = teal if r["holm"] < 0.05 else blue
    ax.plot([r["low"], r["high"]], [i, i], color=color, lw=1.5)
    ax.scatter(r["delta"], i, color=color, s=23)
    ax.text(16, i, "%+.2f" % r["delta"], va="center", color=color)
ax.set(
    yticks=range(10),
    yticklabels=[
        "Same fold",
        "Gap only",
        "Ordering only",
        "Linear only",
        "No softmax",
        "No MMD",
        "No leave-one-out",
        "No margin",
        "No retained CE",
        "Frozen target",
    ],
    xlim=(-2, 18.9),
    xticks=range(-2, 17, 2),
    xlabel="Fresh ERB difference (full objective minus variant)",
)
ax.invert_yaxis()
ax.grid(axis="x", color="#e0e6ea", lw=0.6)
ax.set_axisbelow(True)
finish(fig)
fig, axes = start(2.4)
for ax, d in zip(axes, ds):
    for m in [
        "salun",
        "scrub",
        "scar",
        "sure",
        "bad_teacher",
        "neggrad_plus",
        "retain_ft",
        "cross",
    ]:
        if (d, m) not in main:
            continue
        y = np.array([main[d, m]["joint_u" + t] for t in times])
        s = np.array([spread[d, m]["joint_u" + t] for t in times])
        col = {"cross": teal, "retain_ft": red}.get(m, grey)
        if col != grey:
            ax.fill_between(range(5), y - s, y + s, color=col, alpha=0.14)
        ax.plot(
            range(5),
            y,
            "o-",
            color=col,
            lw=1.6 if col != grey else 0.7,
            ms=4 if col != grey else 1.5,
        )
    ax.set(
        ylim=(0.29, 1.02),
        xticks=range(5),
        xticklabels=times,
        yticks=[0.3, 0.5, 0.7, 0.9, 1],
    )
axes[0].set_ylabel("Joint AUROC")
axes[1].set_xlabel("Weight updates")
finish(fig)
pdf.close()
