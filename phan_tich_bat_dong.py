"""Dem bat dong giua 3 bac si tren VinDr-CXR (Kaggle train.csv). Khong can anh.

Ghep hop (complete-link: moi cap trong cum phai co IoU >= nguong, moi bac si toi da 1 hop/cum):
  Buoc 1: ghep cung ten benh.  Buoc 2: ghep cac cum con lai khac ten benh.
Chay: python3 phan_tich_bat_dong.py
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "ket_qua"


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def merge(clusters, I, rad, thr, ok):
    """Gop dan tu cap giong nhat; diem cua cap cum = IoU nho nhat (complete-link)."""
    while True:
        best, pair = thr, None
        for i, j in combinations(range(len(clusters)), 2):
            A, B = clusters[i], clusters[j]
            if not ok(A, B) or {rad[k] for k in A} & {rad[k] for k in B}:
                continue
            s = min(I[x, y] for x in A for y in B)
            if s >= best and (pair is None or s > best):
                best, pair = s, (i, j)
        if pair is None:
            return clusters
        i, j = pair
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]


def analyse(df, thr):
    rows = []
    for img, g in df.groupby("image_id", sort=False):
        box = g[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        rad, cls = g.rad_id.to_numpy(), g.class_name.to_numpy()
        n = len(g)
        I = np.zeros((n, n))
        for i, j in combinations(range(n), 2):
            I[i, j] = I[j, i] = iou(box[i], box[j])
        C = merge([[i] for i in range(n)], I, rad, thr, lambda A, B: cls[A[0]] == cls[B[0]])
        C = merge(C, I, rad, thr, lambda A, B: True)
        readers_of = {c: set(rad[cls == c]) for c in set(cls)}
        for c in C:
            names = [cls[k] for k in c]
            maj = max(sorted(set(names)), key=names.count)
            p = [I[x, y] for x, y in combinations(c, 2)]
            rows.append((img, maj, len(c), len(set(names)) > 1,
                         np.mean(p) if p else np.nan,
                         # hop le, nhung bac si khac co danh dau cung benh o cho khac
                         len(c) == 1 and len(readers_of[maj]) > 1,
                         rad[c[0]] if len(c) == 1 else ""))
    return pd.DataFrame(rows, columns="image_id cls n_readers class_diff mean_iou same_class_elsewhere solo_reader".split())


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(HERE / "data" / "train.csv")
    a = d[d.class_id != 14].copy()
    print("Anh benh:", a.image_id.nunique(), "| tong hop:", len(a))

    print("\n== Muc anh: so bac si danh dau it nhat 1 ton thuong ==")
    print(a.groupby("image_id").rad_id.nunique().value_counts().to_string())

    print("\n== Muc anh x benh: so bac si neu ten benh (khong phu thuoc IoU) ==")
    v = a.groupby(["image_id", "class_name"]).rad_id.nunique()
    t = v.groupby("class_name").value_counts(normalize=True).unstack(fill_value=0)
    t["n"] = v.groupby("class_name").size()
    t.to_csv(OUT / "dong_thuan_theo_benh.csv")
    print(t.sort_values(3).round(3).to_string())
    print("Tat ca:", v.value_counts(normalize=True).round(3).to_dict())
    print("Anh ma ca 3 neu dung cung tap benh:",
          round(a.groupby(["image_id", "rad_id"]).class_name.agg(lambda s: frozenset(s))
                .groupby("image_id").nunique().eq(1).mean(), 3))

    summ = []
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6):
        c = analyse(a, thr)
        m = c[c.n_readers > 1]
        same = m[~m.class_diff]
        summ.append(dict(IoU=thr, n_cum=len(c),
                         **{f"{k}/3": (c.n_readers == k).mean() for k in (1, 2, 3)},
                         le_nhung_cung_benh_cho_khac=c[c.n_readers == 1].same_class_elsewhere.mean(),
                         khac_ten=m.class_diff.mean(),
                         iou_tb_cung_ten=same.mean_iou.mean(),
                         phi_so_iou_vs_khac_ten=m.mean_iou.corr(m.class_diff.astype(float)),
                         phi_thieu_nguoi_vs_khac_ten=(m.n_readers < 3).astype(float).corr(m.class_diff.astype(float)),
                         corr_thieu_nguoi_vs_iou=(m.n_readers < 3).astype(float).corr(m.mean_iou)))
        if thr == 0.4:
            per = c.groupby("cls").agg(n=("n_readers", "size"),
                                       mot=("n_readers", lambda s: (s == 1).mean()),
                                       ba=("n_readers", lambda s: (s == 3).mean()))
            per["khac_ten"] = m.groupby("cls").class_diff.mean()
            per["iou"] = same.groupby("cls").mean_iou.mean()
            per.to_csv(OUT / "cum_theo_benh_iou04.csv")
            print("\n== Theo benh, IoU 0.4 ==\n", per.sort_values("mot").round(2).to_string())
            print("Hop le theo bac si:", c.solo_reader.value_counts().head(4).to_dict())
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "theo_nguong_iou.csv", index=False)
    print("\n== Theo nguong ==\n", s.round(3).T.to_string())

    print("\n== Thoi quen R8/R9/R10 tren dung cac anh ca ba cung doc ==")
    trio = a.groupby("image_id").rad_id.agg(lambda q: set(q) == {"R8", "R9", "R10"})
    q = a[a.image_id.isin(trio[trio].index)].copy()
    q["area"] = (q.x_max - q.x_min) * (q.y_max - q.y_min)
    print("So anh:", q.image_id.nunique())
    print("Hop/anh:", (q.groupby("rad_id").size() / q.image_id.nunique()).round(2).to_dict())
    tab = q.drop_duplicates(["image_id", "rad_id", "class_name"]).groupby(["class_name", "rad_id"]).size().unstack(fill_value=0)
    print(tab.to_string())
    print("Dien tich trung vi:", q.groupby("rad_id").area.median().to_dict())


if __name__ == "__main__":
    main()
