"""Analysis 8: transfer summary table across CIFAR-10, CIFAR-100, DermaMNIST, OrganSMNIST (single seed)."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *

style()
rows = []
c10h = pd.read_csv(RES / "cifar10_pipeline_rerun" / "summary.csv")
c10b = pd.read_csv(RES / "cifar10_baseline_pipeline_rerun" / "summary.csv")
for _, r in pd.concat([c10h, c10b]).iterrows():
    rows.append(dict(dataset="CIFAR-10", model=r.configuration, resolution=int(32 if r.configuration.startswith("Hybrid") else 224),
                     accuracy=r.accuracy, macro_f1=r.macro_f1, params=r.trainable_parameters, train_s=r.total_training_seconds,
                     best_epoch=r.best_epoch, status=r.status))
c100 = pd.read_csv(RES / "cifar100_pipeline_rerun" / "summary.csv")
for _, r in c100.iterrows():
    rows.append(dict(dataset="CIFAR-100", model=r.configuration, resolution=int(r.input_resolution), accuracy=r.accuracy,
                     macro_f1=r.macro_f1, params=r.trainable_parameters, train_s=r.total_training_seconds,
                     best_epoch=r.best_epoch, status=r.status))
mm = json.load(open(RES / "medmnist_transfer" / "results.json"))
for e in mm["experiments"]:
    rows.append(dict(dataset=e["dataset"], model=e["model"], resolution=e["input_resolution"], accuracy=e["accuracy"],
                     macro_f1=e["macro_f1"], params=e["parameter_count"], train_s=e["total_training_seconds"],
                     best_epoch=e["best_epoch"], status=e["status"]))
L = pd.DataFrame(rows)
print(L.status.value_counts().to_dict())
L = L[L.status == "completed"]
L["dataset"] = pd.Categorical(L.dataset, ["CIFAR-10", "CIFAR-100", "DermaMNIST", "OrganSMNIST"], ordered=True)
mo = ["HybridCNN_GWO_Run1", "HybridCNN_GWO_Run3", "HybridCNN_WOA_Run3", "efficientnet-b0", "mobilenetv3-large", "shufflenetv2-1.5x"]
L["model"] = pd.Categorical(L.model, mo, ordered=True)
L = L.sort_values(["dataset", "model"])
save_table(L, "transfer_long", floatfmt="{:.4f}")

W = L.pivot(index="model", columns="dataset", values=["accuracy", "macro_f1"])
wide = pd.DataFrame({"Model": [str(x) for x in W.index],
                     "Input": [int(L[L.model == m_].resolution.iloc[0]) for m_ in W.index]})
for d in ["CIFAR-10", "CIFAR-100", "DermaMNIST", "OrganSMNIST"]:
    wide[f"{d} Acc"] = W[("accuracy", d)].values
    wide[f"{d} F1"] = W[("macro_f1", d)].values
wide["Params (CIFAR-10, M)"] = [L[(L.model == m_) & (L.dataset == "CIFAR-10")].params.iloc[0] / 1e6 for m_ in W.index]
save_table(wide, "transfer_summary", floatfmt="{:.4f}",
           note="Single run (seed 42) per cell; no repeated trials, no significance testing. HybridCNN inputs are 32x32, torchvision "
                "baselines 224x224 (from scratch, ToTensor only); differences in resolution confound model comparisons. "
                "HybridCNN rows are CIFAR-10-optimised configurations (GWO run 1 and 3, WOA run 3); PSO/BWRP configurations were not transferred.")
print(wide.to_string())

# ranks per dataset
rk = L.copy()
rk["rank_acc"] = rk.groupby("dataset", observed=True).accuracy.rank(ascending=False)
rk["rank_f1"] = rk.groupby("dataset", observed=True).macro_f1.rank(ascending=False)
rkt = rk.pivot(index="model", columns="dataset", values="rank_acc").reset_index()
rkt["mean_rank_acc"] = rkt[["CIFAR-10", "CIFAR-100", "DermaMNIST", "OrganSMNIST"]].mean(axis=1)
save_table(rkt.rename(columns={"model": "Model"}), "transfer_accuracy_ranks", floatfmt="{:.1f}",
           note="Rank 1 = highest accuracy within dataset (6 models). Descriptive only.")
print(rkt.to_string())

# figure
cols = {"HybridCNN_GWO_Run1": "#0072B2", "HybridCNN_GWO_Run3": "#56B4E9", "HybridCNN_WOA_Run3": "#009E73",
        "efficientnet-b0": "#D55E00", "mobilenetv3-large": "#E69F00", "shufflenetv2-1.5x": "#CC79A7"}
hatch = {m_: ("" if m_.startswith("Hybrid") else "//") for m_ in mo}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ds = ["CIFAR-10", "CIFAR-100", "DermaMNIST", "OrganSMNIST"]
w = 0.13
for ax, (col, lab) in zip(axes, (("accuracy", "Test accuracy"), ("macro_f1", "Test macro-F1"))):
    for i, m_ in enumerate(mo):
        vals = [L[(L.model == m_) & (L.dataset == d)][col].iloc[0] for d in ds]
        ax.bar(np.arange(4) + (i - 2.5) * w, vals, w, color=cols[m_], edgecolor="k", linewidth=0.5, hatch=hatch[m_],
               label=m_ + (" (32 px)" if m_.startswith("Hybrid") else " (224 px)"))
    ax.set_xticks(range(4)); ax.set_xticklabels(ds); ax.set_ylabel(lab); ax.set_ylim(0.4, 1.0)
axes[0].legend(fontsize=7.5, loc="lower left", ncol=2)
axes[0].set_title("(a) Accuracy (single seed per cell)"); axes[1].set_title("(b) Macro-F1 (single seed per cell)")
fig.tight_layout(); savefig(fig, "fig14_transfer_summary")
