"""Gop du doan o vuong cua ca 5 phan (45 mo hinh): moi anh duoc doan boi mo hinh khong hoc anh do.
mAP@0.4 tinh 1 lan tren tat ca anh + bootstrap theo anh (1000 lan). Ghi vao ket_qua/o_vuong/gop5/."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from phat_hien_giau_bac_si import CACH, R, ap, chon_anh, khop

HERE = Path(__file__).resolve().parent
O = HERE / "ket_qua/o_vuong"
C = ["x1", "y1", "x2", "y2"]
NB = 1000


def nap():
    ids, a = chon_anh(HERE / "data/train.csv")
    a = a.join(pd.read_csv(HERE / "data/png1024/kich_thuoc.csv").set_index("image_id"), on="image_id")
    a["x1"], a["x2"] = a.x_min / a.rong, a.x_max / a.rong
    a["y1"], a["y2"] = a.y_min / a.cao, a.y_max / a.cao
    a[C] = a[C].clip(0, 1)
    return np.array(ids), a


def mot(viec):
    r, cach = viec
    ids, a = nap()
    n = len(ids)
    fold = np.random.default_rng(0).permutation(n) % 5
    vt = {i: k for k, i in enumerate(ids)}
    rng = np.random.default_rng(0)
    W = np.ones((NB + 1, n), np.float32)
    for b in range(NB):
        W[b + 1] = np.bincount(rng.integers(0, n, n), minlength=n)
    ps = []
    for f in range(5):
        p = dict(np.load(O / f"f{f}_{r}_{cach}_i1024_e30.npz"))
        p["img"] = p["img"].astype(str)
        assert set(p["img"]) <= set(ids[fold == f]), (f, r, cach)
        ps.append(p)
    p = {k: np.concatenate([q[k] for q in ps]) for k in ps[0]}
    g = a[a.rad_id == r]
    gt = {(i, int(k)): v[C].to_numpy(float) for (i, k), v in g.groupby(["image_id", "class_id"])}
    tp = khop(p, gt)
    pi = np.array([vt[i] for i in p["img"]], int)
    gi, gk = g.image_id.map(vt).to_numpy(), g.class_id.to_numpy()
    kq = np.full((NB + 1, 14), np.nan)
    for k in range(14):
        m = np.flatnonzero(p["cls"] == k)
        m = m[np.argsort(-p["conf"][m], kind="stable")]  # xep san, ap() xep lai rat nhanh
        for b in range(NB + 1):
            kq[b, k] = ap(p["conf"][m], tp[m], W[b, pi[m]].astype(float), W[b, gi[gk == k]].sum())
    return viec, kq, [int((gk == k).sum()) for k in range(14)]


if __name__ == "__main__":
    out = O / "gop5"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(9) as ex:
        kq = {v: (q, s) for v, q, s in ex.map(mot, [(r, c) for r in R for c in CACH])}
    np.savez(out / "boot.npz", **{f"{r}_{c}": q for (r, c), (q, _) in kq.items()})
    pd.DataFrame({f"{r} {c}": q[0] for (r, c), (q, _) in kq.items()}).T.round(4).to_csv(out / "ap_theo_benh.csv")
    pd.DataFrame({r: kq[(r, "wbf_du")][1] for r in R}).to_csv(out / "so_o.csv")
    dong = []
    for tap, rs in [(r, [r]) for r in R] + [("trung binh", R)]:
        A = {c: np.mean([kq[(r, c)][0] for r in rs], 0) for c in CACH}
        M = {c: np.nanmean(A[c], 1) for c in CACH}
        for c in CACH:
            dong.append((tap, c, M[c][0], *np.percentile(M[c][1:], [2.5, 97.5])))
        for x, y in (("wbf_du", "dong_thuan"), ("giu_nguyen", "dong_thuan"), ("giu_nguyen", "wbf_du")):
            d = M[x] - M[y]
            dong.append((tap, f"{x} - {y}", d[0], *np.percentile(d[1:], [2.5, 97.5])))
            if tap == "trung binh":
                e = A[x] - A[y]
                for k in range(14):
                    dong.append((f"benh {k}", f"{x} - {y}", e[0, k], *np.nanpercentile(e[1:, k], [2.5, 97.5])))
    t = pd.DataFrame(dong, columns=["tap", "cach", "mAP40", "lo95", "hi95"])
    t.to_csv(out / "tong_hop.csv", index=False)
    print(t.round(4).to_string())
