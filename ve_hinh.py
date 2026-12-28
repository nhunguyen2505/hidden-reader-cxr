"""Ve 4 hinh cua bai bao (PDF vector) tu cac bang trong ket_qua/. Ghi vao ket_qua/hinh/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from thu_nghiem_giau_bac_si import HERE

K = HERE / "ket_qua"
O = K / "hinh"
O.mkdir(exist_ok=True)
XANH, CAM, MUC, PHU, LUOI = "#257de0", "#f47230", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "Arial", "font.size": 7.5, "axes.edgecolor": PHU,
                     "axes.linewidth": 0.6, "text.color": MUC, "axes.labelcolor": MUC, "xtick.color": MUC,
                     "ytick.color": MUC, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.size": 0})
TEN = ["Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "ILD", "Infiltration",
       "Lung opacity", "Nodule/mass", "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
       "Pulmonary fibrosis"]


def luu(f, ten):
    f.savefig(O / f"{ten}.pdf", bbox_inches="tight", pad_inches=0.02)
    f.savefig(O / f"{ten}.png", bbox_inches="tight", pad_inches=0.02, dpi=170)
    plt.close(f)


def so_do():
    f, ax = plt.subplots(figsize=(7.1, 2.35))
    ax.set(xlim=(0, 100), ylim=(0, 33))
    ax.axis("off")

    def o(x, y, w, h, t, mau="white", vien=PHU, chu=MUC, dam=False, ke="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=mau, ec=vien, lw=0.9, ls=ke))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=chu, weight="bold" if dam else "normal", linespacing=1.25)

    def ten(a, b, mau=PHU, ke="-", cong=0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=mau, ls=ke, shrinkA=1,
                                     shrinkB=1, connectionstyle=f"arc3,rad={cong}"))

    for x, t in ((8, "Independent readings"), (32.5, "Training labels"), (62, "Model"), (87, "Evaluation")):
        ax.text(x, 31.5, t, ha="center", va="center", color=PHU, weight="bold")
    nhat = "#e9f2fc"
    o(1, 22.5, 14, 6, "Reader A", nhat, XANH)
    o(1, 14, 14, 6, "Reader B", nhat, XANH)
    o(1, 2, 14, 6, "Hidden reader", "#fdeee5", CAM, dam=True)
    for y, t in ((22.5, "Consensus: keep only\nwhat A and B both mark"), (14, "Keep all evidence: soft\nlabels / all or raw boxes")):
        o(21.5, y, 23, 6.4, t)
        for y0 in (25.5, 17):
            ten((15.3, y0), (21.2, y + 3.2))
        ten((44.8, y + 3.2), (52.2, y + 3.2))
        o(52.5, y, 19, 6.4, "Classifier or detector", )
        ten((71.8, y + 3.2), (78.2, y + 3.2 if y > 15 else 18.5))
    o(78.5, 14, 18, 14.9, "Predictions on\nunseen images,\nscored against the\nhidden reader")
    ax.plot([15.3, 87.5], [5, 5], color=CAM, lw=0.9, ls=(0, (4, 2)))
    ten((87.5, 5), (87.5, 13.8), CAM)
    ax.text(48, 6.6, "never used for training, calibration or model selection", ha="center", color=PHU, style="italic")
    ax.text(48, 0.8, "Repeated with each reader hidden in turn, over five folds", ha="center", color=PHU)
    luu(f, "fig_protocol")


def auc():
    b = pd.read_csv(K / "auc_ap_theo_benh.csv")
    b = b[(b.tap == "trio") & (b.diem == "AUC")].sort_values("hieu").reset_index(drop=True)
    f, ax = plt.subplots(figsize=(3.4, 2.9))
    y = np.arange(14)
    ax.hlines(y, b.gop, b.mem, color="#bbbbbb", lw=1.6, zorder=1)
    ax.scatter(b.gop, y, s=24, color=CAM, marker="s", zorder=3, label="Consensus", edgecolor="white", lw=0.6)
    ax.scatter(b.mem, y, s=28, color=XANH, zorder=3, label="Soft", edgecolor="white", lw=0.6)
    for i, r in b.iterrows():
        ax.text(1.005, i, f"+{r.hieu:.3f}", va="center", ha="right", color=PHU, fontsize=6.8)
    ax.text(1.005, 14.05, "Gain", ha="right", va="center", color=PHU, fontsize=6.8)
    ax.set_yticks(y, [TEN[int(c)] for c in b.benh])
    ax.set(xlim=(0.66, 1.005), ylim=(-0.7, 14.5), xlabel="AUC against the hidden radiologist", xticks=[0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
    ax.grid(axis="x", color=LUOI, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, handletextpad=0.2)
    luu(f, "fig_auc")


def o_vuong():
    t = pd.read_csv(K / "o_vuong/gop5/tong_hop.csv")
    t = t[t.tap.str.startswith("benh") & (t.cach == "giu_nguyen - dong_thuan")].copy()
    t["c"] = t.tap.str.split().str[1].astype(int)
    t = t.sort_values("mAP40").reset_index(drop=True)
    f, ax = plt.subplots(figsize=(3.4, 2.75))
    y = np.arange(14)
    ax.axvline(0, color=PHU, lw=0.8)
    ax.hlines(y, t.lo95, t.hi95, color=XANH, lw=1.4)
    ax.scatter(t.mAP40, y, s=26, color=XANH, zorder=3, edgecolor="white", lw=0.6)
    ax.set_yticks(y, [TEN[c] for c in t.c])
    ax.set(ylim=(-0.7, 13.7), xlabel="AP@0.4, no fusion minus consensus boxes (95% CI)")
    ax.grid(axis="x", color=LUOI, lw=0.5)
    ax.set_axisbelow(True)
    luu(f, "fig_box")


def lien_he():
    d = pd.read_csv(K / "them_lien_he.csv", index_col=0)
    f, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw=dict(wspace=0.22))
    hai = [(d.pho_bien * 100, d.hieu_auc, "Prevalence (%), log scale", "AUC gain, soft minus consensus",
            "(a) Image level", {3: (0, -10, "center"), 7: (4, 4, "left"), 5: (5, 0, "left"), 12: (5, -2, "left"), 1: (5, 0, "left"),
                                6: (5, 0, "left"), 9: (5, 0, "left"), 13: (4, 5, "left"), 11: (5, 0, "left"), 10: (-5, 0, "right"), 0: (0, 6, "center")}),
           (d.kappa, d.mat_ap_o * 100, r"Mean pairwise Cohen's $\kappa$", "AP lost with consensus boxes (%)",
            "(b) Box level", {9: (-7, -10, "left"), 7: (0, 5, "center"), 5: (0, 5, "center"), 11: (0, -10, "center"), 1: (4, -8, "left"),
                              0: (0, 5, "center"), 3: (0, -9, "center"), 10: (0, 5, "center"), 13: (-5, 0, "right"), 12: (0, 5, "center")})]
    for x, (a, b, lx, ly, tt, vt) in zip(ax, hai):
        x.scatter(a, b, s=26, color=XANH, edgecolor="white", lw=0.6, zorder=3)
        for c in range(14):
            dx, dy, ha = vt.get(c, (5, 0, "left"))
            x.annotate(TEN[c], (a[c], b[c]), (dx, dy), textcoords="offset points", ha=ha, va="center" if dy == 0 else "baseline",
                       fontsize=6.5, color=MUC)
        x.set(xlabel=lx, ylabel=ly)
        x.set_title(tt, loc="left", fontsize=8, weight="bold")
        x.grid(color=LUOI, lw=0.5)
        x.set_axisbelow(True)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1.2, 90)
    ax[0].set_ylim(-0.004, 0.103)
    ax[0].set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax[0].minorticks_off()
    ax[1].set_xlim(0.27, 0.80)
    ax[1].set_ylim(-9, 70)
    luu(f, "fig_relation")


if __name__ == "__main__":
    so_do(), auc(), o_vuong(), lien_he()
