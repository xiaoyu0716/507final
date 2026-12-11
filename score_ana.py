import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
# analyze vendi_score csv file using pandas

ROOT_DIR = Path(__file__).resolve().parent
file_path = ROOT_DIR / "result/vendi_score.csv/"
df = pd.read_csv(file_path)

summary_df = df.groupby(["num_classes","samples_each","repre_method","dim"], dropna=False).agg(
    vendi_mean = ("vendi_score", "mean"),
    vendi_std = ("vendi_score", "std")
    ).reset_index()
summary_df.to_csv(ROOT_DIR / "result/summary1_vendi_score.csv/")
summary_df["representation"] = summary_df.apply(
    lambda row: f"MNIST-{int(row["dim"])}" if row["repre_method"] == "mnist" else row["repre_method"],
    axis = 1
    )
summary_df["score"] =summary_df.apply(
    lambda row: f"{row["vendi_mean"]:.2f} ± {row["vendi_std"]:.2f}",
    axis = 1
)
summary_df.to_csv(ROOT_DIR / "result/summary_vendi_score.csv/")
summary_10_df = summary_df.loc[summary_df["samples_each"] == 10, ["num_classes", "representation", "vendi_mean", "score"]]
# ["num_classes", "representation", "score"]
summary_10_df.to_csv(ROOT_DIR / "result/summary_size10.csv/")

## choose number of class = 10
class_df = summary_df.loc[ summary_df["num_classes"] == 10, ["samples_each", "representation", "score"]]
class_df.to_csv(ROOT_DIR / "result/class_10_summary.csv")
print(summary_10_df.columns)
print(summary_df.count())

##plot 
fig, ax = plt.subplots(figsize=(10, 6))

plot_df = summary_df.loc[
    summary_df["samples_each"] == 10
    ,['num_classes', 'vendi_mean',
       'vendi_std', 'representation']]
print(plot_df.columns)
for representation, group in plot_df.groupby("representation"):
    # print(representation)
    # print(group)
    # plt.plot(
    #     group["num_classes"],
    #     group["vendi_mean"],
    #     marker="o",
    #     label=representation
    # )
    line, = ax.plot(
        group["num_classes"],
        group["vendi_mean"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label=representation
    )

    ax.fill_between(
        group["num_classes"],
        group["vendi_mean"] - group["vendi_std"],
        group["vendi_mean"] + group["vendi_std"],
        alpha=0.12,
        color=line.get_color()
    )

ax.set_xlabel("Number of Classes", fontsize=12)
ax.set_ylabel("Vendi Score", fontsize=12)
ax.set_xticks(range(1, 11))
ax.legend(ncol=2, fontsize=10)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig("result/vendi_num_classes.pdf", bbox_inches="tight")
fig.savefig("result/vendi_num_classes.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)
### plot2, x-axis sample each
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xticks(range(3, 13))
plot_df = summary_df.loc[
    summary_df["num_classes"] == 10
    ,['samples_each', 'vendi_mean',
       'vendi_std', 'representation']]
print(plot_df.columns)
for representation, group in plot_df.groupby("representation"):

    line, = ax.plot(
        group["samples_each"],
        group["vendi_mean"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label=representation
    )

    ax.fill_between(
        group["samples_each"],
        group["vendi_mean"] - group["vendi_std"],
        group["vendi_mean"] + group["vendi_std"],
        alpha=0.12,
        color=line.get_color()
    )

ax.set_xlabel("Sample Size of Each Classes", fontsize=12)
ax.set_ylabel("Vendi Score", fontsize=12)
ax.legend(ncol=2, fontsize=10)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig("result/vendi_num_samples.png", dpi=300, bbox_inches="tight")
plt.show()