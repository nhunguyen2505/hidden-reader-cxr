"""Phan tich them tu ket qua da luu (khong hoc lai):
1. so o vuong dung de hoc cua moi cach;  2. mAP o cac nguong IoU khac;
3. lien he kappa / ty le pho bien voi muc loi cua nhan mem (AUC) va o vuong (AP).
Ghi ket_qua/them_*.csv."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import gop_o_vuong as g5
from phat_hien_giau_bac_si import CACH, R, ap, khop, tao_nhan
from thu_nghiem_giau_bac_si import HERE, nap_nhan

K = HERE / "ket_qua"
NGUONG = (0.3, 0.4, 0.5, 0.6)


def dem(v):
    r, c = v
    _, a = g5.nap()
    t = tao_nhan(a[a.rad_id != r], c, 0.4)
    return r, c, len(t), t.image_id.nunique(), *np.bincount(t.class_id.astype(int), minlength=14)


def map_iou(v):
    r, c = v
    ids, a = g5.nap()
    ps = [dict(np.load(g5.O / f"f{f}_{r}_{c}_i1024_e30.npz")) for f in range(5)]
    p = {k: np.concatenate([q[k] for q in ps]) for k in ps[0]}
    p["img"] = p["img"].astype(str)
    g = a[a.rad_id == r]
    gt = {(i, int(k)): x[g5.C].to_numpy(float) for (i, k), x in g.groupby(["image_id", "class_id"])}
    n = np.bincount(g.class_id, minlength=14)
    o = np.ones(len(p["conf"]))
    kq = []
    for t in NGUONG:
        tp = khop(p, gt, t)
        kq.append(np.mean([ap(p["conf"][m], tp[m], o[m], n[k]) for k in range(14) for m in [p["cls"] == k]]))
    return r, c, *kq


def hang(x):
    return pd.Series(x).rank().to_numpy()


def spearman(x, y, n=20000):
    x, y = hang(x), hang(y)
    r = np.corrcoef(x, y)[0, 1]
    g = np.random.default_rng(0)
    q = np.array([np.corrcoef(x, g.permutation(y))[0, 1] for _ in range(n)])
    return round(r, 3), round((np.sum(np.abs(q) >= abs(r) - 1e-12) + 1) / (n + 1), 4)


if __name__ == "__main__":
    v = [(r, c) for r in R for c in CACH]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(list(ex.map(dem, v)), columns=["giau", "cach", "so_o", "so_anh_co_o", *range(14)])
        m = pd.DataFrame(list(ex.map(map_iou, v)), columns=["giau", "cach", *NGUONG])
    d.to_csv(K / "them_so_o_hoc.csv", index=False)
    m.to_csv(K / "them_map_iou.csv", index=False)
    print(d.iloc[:, :4].to_string(), d.groupby("cach").so_o.mean(), m.round(4).to_string(), m.groupby("cach")[list(NGUONG)].mean().round(4), sep="\n")
    _, Y = nap_nhan(HERE / "data/train.csv")
    kap = []
    for c in range(14):
        q = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            x, y = Y[:, i, c], Y[:, j, c]
            po, pe = (x == y).mean(), x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
            q.append((po - pe) / (1 - pe))
        kap.append(np.mean(q))
    kap, pre = np.array(kap), Y.mean((0, 1))
    b = pd.read_csv(K / "auc_ap_theo_benh.csv")
    b = b[b.tap == "trio"]
    au, a_ = b[b.diem == "AUC"], b[b.diem == "AP"]
    t = pd.read_csv(K / "o_vuong/gop5/ap_theo_benh.csv", index_col=0)
    M = {c: t.loc[[f"{r} {c}" for r in R]].mean().to_numpy() for c in CACH}
    mat = (M["giu_nguyen"] - M["dong_thuan"]) / M["giu_nguyen"]
    pd.DataFrame(dict(kappa=kap, pho_bien=pre, hieu_auc=au.hieu.to_numpy(), hieu_ap=a_.hieu.to_numpy(), mat_ap_o=mat)).to_csv(K / "them_lien_he.csv")
    for ten, x in (("hieu AUC", au.hieu), ("hieu AP anh", a_.hieu), ("mat AP o tuong doi", mat)):
        print(ten, "| kappa", spearman(kap, x), "| pho bien", spearman(pre, x))
    print(kap.round(2), pre.round(3), mat.round(3))
