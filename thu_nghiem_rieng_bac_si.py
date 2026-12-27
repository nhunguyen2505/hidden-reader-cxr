"""Hoc rieng tung bac si (perspective dang manh) tren R8, R9, R10; 14 benh, muc anh.

Moi phan anh (fold), 3 mo hinh hoc nhan cua CA 3 bac si, roi doan nhan cua TUNG bac si tren anh chua thay:
  gop3 : hoc nhan da so (>= 2/3 bac si neu benh) -> mot dap an chung (giong tinh than WBF / bo phieu)
  mem3 : hoc ti le bac si neu benh (0, 1/3, 2/3, 1) -> van la mot con so chung
  rieng: 1 mang, 3 dau ra R8/R9/R10, moi dau chi hoc nhan cua chinh bac si do
Kieu nao cung duoc can chinh rieng cho TUNG bac si tren phan val. Nhu vay gop3, mem3 cung co
lech rieng theo bac si; neu 'rieng' van tot hon thi mo hinh hoc duoc cach doc anh rieng cua tung nguoi.
Them: ma tran dau h -> bac si r (dau cua nguoi nay dem doan nguoi kia).

  python thu_nghiem_rieng_bac_si.py            (5 phan, 15 mo hinh)
  python thu_nghiem_rieng_bac_si.py --nhanh    (1 phan, 3 mo hinh)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from thu_nghiem_giau_bac_si import HERE, R, boot, brier, can_chinh, dung, huan_luyen, logloss, nap_nhan

KIEU = ("gop3", "mem3", "rieng")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=HERE / "data/train.csv")
    p.add_argument("--png", type=Path, default=HERE / "data/png512")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--nhanh", action="store_true")
    p.add_argument("--gia", action="store_true", help="khong tai trong so ImageNet, chi de thu ma")
    z = p.parse_args()
    ids, Y = nap_nhan(z.csv)
    thieu = [i for i in ids if not (z.png / f"{i}.png").exists()]
    if thieu:
        raise SystemExit(f"Thieu {len(thieu)}/{len(ids)} anh PNG trong {z.png}")
    out = HERE / "ket_qua"
    cache = out / "cache_rieng"
    cache.mkdir(parents=True, exist_ok=True)
    N = len(ids)
    fold = np.random.default_rng(0).permutation(N) % 5  # cung cach chia voi thu nghiem giau bac si
    nhan = {"gop3": (Y.sum(1) >= 2).astype(np.float32), "mem3": Y.mean(1), "rieng": Y.reshape(N, 42)}

    P = {k: np.full((N, 3, 14), np.nan) for k in ("nen",) + KIEU}
    X = np.full((N, 3, 3, 14), np.nan)  # X[:, h, r] = dau cua bac si h, can chinh va cham theo bac si r
    for f in range(1 if z.nhanh else 5):
        te, va = np.where(fold == f)[0], np.where(fold == (f + 1) % 5)[0]
        tr = np.where((fold != f) & (fold != (f + 1) % 5))[0]
        P["nen"][te] = Y[np.concatenate([tr, va])].mean(0)
        for k in KIEU:
            print(f"fold {f} kieu {k}", flush=True)
            luu = cache / f"f{f}_{k}_s{z.size}_e{z.epochs}_b{z.batch}{'_gia' if z.gia else ''}.npz"
            if luu.exists():
                zv, zt = (np.load(luu)[q] for q in ("zv", "zt"))
            else:
                ck = luu.with_suffix(".dang_hoc.pt")
                zv, zt = huan_luyen(ids, nhan[k], tr, va, te, z, 100 + 10 * f + KIEU.index(k), ck)
                tam = luu.with_name("tam.npz")
                np.savez(tam, zv=zv, zt=zt)
                tam.replace(luu)
                ck.unlink(missing_ok=True)
            for r in range(3):
                if k == "rieng":
                    for h in range(3):
                        s = slice(14 * h, 14 * h + 14)
                        X[te, h, r] = dung(zt[:, s], can_chinh(zv[:, s], Y[va, r]))
                    P[k][te, r] = X[te, r, r]
                else:
                    P[k][te, r] = dung(zt, can_chinh(zv, Y[va, r]))
        np.savez(out / "du_doan_rieng.npz", **P, X=X, ids=np.array(ids), Y=Y)
    t, m = bao_cao(P, X, Y)
    t.to_csv(out / "rieng_bac_si.csv", index=False)
    m.to_csv(out / "rieng_ma_tran.csv")


def bao_cao(P, X, Y):
    co = ~np.isnan(P["rieng"]).any((1, 2))
    y = Y[co]
    rows = []
    for tap, rs in [("ca 3 bac si", [0, 1, 2])] + [(R[r], [r]) for r in range(3)]:
        for ten, L in (("logloss", logloss), ("brier", brier)):
            E = {k: L(P[k][co][:, rs], y[:, rs]).mean((1, 2)) for k in P}
            for a, b in (("gop3", "nen"), ("mem3", "gop3"), ("rieng", "gop3"), ("rieng", "mem3")):
                d, lo, hi = boot(E[a] - E[b])
                rows.append((tap, ten, f"{a} - {b}", E[a].mean(), E[b].mean(), d, lo, hi))
    t = pd.DataFrame(rows, columns="tap diem so_sanh a b hieu lo95 hi95".split())
    print(f"\nSo anh cham: {co.sum()}. Hieu AM la kieu dung truoc tot hon; khoang 95% khong chua 0 moi dang tin.\n",
          t.round(4).to_string())

    Xc = X[co]
    m = pd.DataFrame([[logloss(Xc[:, h, r], y[:, r]).mean() for r in range(3)] for h in range(3)],
                     index=[f"dau {q}" for q in R], columns=[f"cham theo {q}" for q in R])
    print("\nMa tran log loss: dau cua bac si (hang) dem doan bac si (cot). Duong cheo nen thap nhat.\n", m.round(4).to_string())
    for r in range(3):
        dung_nguoi = logloss(Xc[:, r, r], y[:, r]).mean(1)
        nguoi_khac = np.mean([logloss(Xc[:, h, r], y[:, r]).mean(1) for h in range(3) if h != r], 0)
        d, lo, hi = boot(dung_nguoi - nguoi_khac)
        print(f"  {R[r]}: dau dung nguoi - dau nguoi khac = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return t, m


if __name__ == "__main__":
    main()
