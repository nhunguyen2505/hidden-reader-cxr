"""AUC va AP muc anh, cham bang nhan bac si bi giau, tu cac file du doan da luu (khong can hoc lai).

Trung binh 14 benh va 3 bac si (vi tri) bi giau; khoang 95% bootstrap theo anh (1000 lan), hieu ghep cap.
Chay: python auc_ap.py [tap ...]  (vd: trio_resnet50; bo trong = tinh het). Tap khong tinh lai thi giu dong cu.
Ghi ket_qua/auc_ap.csv (tong hop) va ket_qua/auc_ap_theo_benh.csv (4.146 anh, tung benh).
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

K = Path(__file__).resolve().parent / "ket_qua"
NB = 1000
VIEC = [("trio", "du_doan.npz", ["gop", "mem"]),
        ("tat_ca_15000", "tat_ca_15000/du_doan.npz", ["gop", "mem"]),
        ("ba_bac_si", "du_doan_rieng.npz", ["gop3", "rieng", "mem3"]),
        ("trio_resnet50", "du_doan_resnet50.npz", ["gop", "mem"]),
        ("trio_hop", "du_doan_hop.npz", ["gop", "mem", "hop"])]


def diem(p, y, W):
    """AUC (diem bang nhau tinh nua) va AP cho tung hang trong so W (B, n)."""
    o = np.argsort(-p, kind="stable")
    p, y, W = p[o], y[o], W[:, o]
    cuoi = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp, fp = np.cumsum(W * y, 1)[:, cuoi], np.cumsum(W * (1 - y), 1)[:, cuoi]
    t0, f0 = np.pad(tp, ((0, 0), (1, 0))), np.pad(fp, ((0, 0), (1, 0)))
    auc = (np.diff(f0, axis=1) * (t0[:, 1:] + t0[:, :-1]) / 2).sum(1) / (tp[:, -1] * fp[:, -1])
    ap = (np.diff(t0, axis=1) * tp / np.maximum(tp + fp, 1e-9)).sum(1) / tp[:, -1]
    return auc, ap


def mot(v):
    f, kieu, h = v
    z = np.load(K / f)
    Y = z["Y"][:, h].astype(float)
    n = len(Y)
    g = np.random.default_rng(0)
    W = np.ones((NB + 1, n), np.float32)
    for b in range(NB):
        W[b + 1] = np.bincount(g.integers(0, n, n), minlength=n)
    P = {k: z[k][:, h].astype(float) for k in kieu}
    # chia lo 100 lan bootstrap de khong ton RAM
    return np.array([[np.concatenate([np.array(diem(P[k][:, c], Y[:, c], W[i:i + 100])) for i in range(0, NB + 1, 100)], 1)
                      for c in range(14)] for k in kieu])


def ghi(moi, f):
    """Ghep voi file cu: chi thay cac tap vua tinh."""
    if (K / f).exists():
        cu = pd.read_csv(K / f)
        moi = pd.concat([cu[~cu.tap.isin(moi.tap)], moi], ignore_index=True)
    moi.to_csv(K / f, index=False)


if __name__ == "__main__":
    viec = [v for v in VIEC if (len(sys.argv) < 2 or v[0] in sys.argv[1:]) and (K / v[1]).exists() and not np.isnan(np.load(K / v[1])[v[2][0]]).any()]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(mot, [(f, k, h) for _, f, k in viec for h in range(3)]))
    dong, benh = [], []
    for i, (ten, _, k) in enumerate(viec):
        A = np.array(R[3 * i:3 * i + 3])  # (h, kieu, benh, auc/ap, 1+NB)
        for m, t in enumerate(("AUC", "AP")):
            M = A[:, :, :, m].mean((0, 2))
            for a, x in enumerate(k):
                dong.append((ten, t, x, M[a, 0], *np.percentile(M[a, 1:], [2.5, 97.5])))
            for a in range(len(k)):
                for b in range(a):
                    d = M[a] - M[b]
                    dong.append((ten, t, f"{k[a]} - {k[b]}", d[0], *np.percentile(d[1:], [2.5, 97.5])))
            for h in range(3):
                d = (A[h, 1, :, m] - A[h, 0, :, m]).mean(0)
                dong.append((ten, t, f"{k[1]} - {k[0]} | giau {h}", d[0], *np.percentile(d[1:], [2.5, 97.5])))
                if "hop" in k:
                    d = (A[h, 1, :, m] - A[h, 2, :, m]).mean(0)
                    dong.append((ten, t, f"mem - hop | giau {h}", d[0], *np.percentile(d[1:], [2.5, 97.5])))
            if len(k) == 2 and ten != "tat_ca_15000":
                for c in range(14):
                    e = A[:, :, c, m].mean(0)
                    d = e[1] - e[0]
                    benh.append((ten, t, c, e[0, 0], e[1, 0], d[0], *np.percentile(d[1:], [2.5, 97.5])))
    t = pd.DataFrame(dong, columns="tap diem kieu gia_tri lo95 hi95".split())
    ghi(t, "auc_ap.csv")
    b = pd.DataFrame(benh, columns="tap diem benh gop mem hieu lo95 hi95".split())
    ghi(b, "auc_ap_theo_benh.csv")
    print(t.round(4).to_string(), b.round(3).to_string(), sep="\n")
