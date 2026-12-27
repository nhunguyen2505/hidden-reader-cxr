"""Giau bac si tren CA 15.000 anh train cua VinDr-CXR (17 bac si, 14 benh, muc anh).

Moi anh co 3 bac si doc, nhung moi anh mot bo 3 khac nhau. Thu tu 3 bac si trong anh
duoc xao ngau nhien (hat giong co dinh) thanh 3 'vi tri'. Luot h: giau bac si o vi tri h
cua moi anh, chi hoc nhan cua hai bac si con lai, cham bang nhan cua nguoi bi giau.
Qua 3 luot, moi bac si cua moi anh test deu bi giau dung mot lan (giong thiet ke R8, R9, R10).
  nen / mem / gop : nhu thu_nghiem_giau_bac_si.py
Bao cao: tat ca, theo nhom anh (bo ba R8-R10 co benh / bo ba khac co benh / ca 3 noi binh thuong),
theo tung bac si bi giau (17 nguoi), va chi o bat dong.

  python thu_nghiem_15000.py --doi        (doi DICOM trong file zip cuoc thi -> PNG 512, chi anh con thieu)
  python thu_nghiem_15000.py --nhanh      (1 phan anh, 6 mo hinh)
  python thu_nghiem_15000.py              (5 phan anh, 30 mo hinh)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from thu_nghiem_giau_bac_si import HERE, boot, brier, can_chinh, dung, huan_luyen, logloss

BO_BA = {"R8", "R9", "R10"}


def nap_nhan(csv):
    """Y[i, vi_tri, benh] va ten bac si o moi vi tri. Vi tri = thu tu xao ngau nhien theo anh."""
    d = pd.read_csv(csv)
    ids = sorted(d.image_id.unique())
    pos = {x: i for i, x in enumerate(ids)}
    rad = d.groupby("image_id").rad_id.apply(lambda s: sorted(set(s))).loc[ids]
    assert (rad.str.len() == 3).all()
    g = np.random.default_rng(1)
    rid = np.array([np.array(r)[g.permutation(3)] for r in rad])  # (N, 3)
    slot = {(ids[i], rid[i, k]): k for i in range(len(ids)) for k in range(3)}
    a = d[d.class_id != 14]
    Y = np.zeros((len(ids), 3, 14), np.float32)
    Y[a.image_id.map(pos), [slot[t] for t in zip(a.image_id, a.rad_id)], a.class_id] = 1
    co_benh = Y.any((1, 2))
    bo_ba = np.array([set(r) == BO_BA for r in rid])
    nhom = np.where(~co_benh, "binh thuong", np.where(bo_ba, "R8-R10 co benh", "bo ba khac co benh"))
    return ids, Y, rid, nhom


# ---------------- doi anh tu file zip ----------------
_ZF = None


def _doi_mot(img, src, out, size):
    global _ZF
    import io
    import zipfile

    import pydicom
    from PIL import Image
    try:
        from pydicom.pixels import apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    f = out / f"{img}.png"
    if f.exists():
        return None
    try:
        if src.suffix == ".zip":
            if _ZF is None:  # moi tien trinh mo zip mot lan
                _ZF = zipfile.ZipFile(src)
            ds = pydicom.dcmread(io.BytesIO(_ZF.read(f"train/{img}.dicom")))
        else:
            ds = pydicom.dcmread(src / f"{img}.dicom")
        x = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            x = x.max() - x
        lo, hi = np.percentile(x, [0.5, 99.5])
        x = (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        tam = out / f"{img}.tam.png"
        Image.fromarray(x).resize((size, size), Image.BILINEAR).save(tam)
        tam.replace(f)
    except Exception as e:
        return f"{img}: {e}"


def doi_anh(ids, z):
    import time
    from functools import partial
    z.png.mkdir(parents=True, exist_ok=True)
    can = [i for i in ids if not (z.png / f"{i}.png").exists()]
    print(f"Can doi {len(can)} anh", flush=True)
    t = time.time()
    loi = []
    with ProcessPoolExecutor(max(1, z.workers)) as ex:
        for k, e in enumerate(ex.map(partial(_doi_mot, src=z.dicom, out=z.png, size=z.size), can, chunksize=16), 1):
            if e:
                loi.append(e)
            if k % 500 == 0:
                print(f"  {k}/{len(can)}  {(time.time() - t) / 60:.0f} phut", flush=True)
    print(f"Xong, loi {len(loi)}", *loi[:10], sep="\n", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=HERE / "data/train.csv")
    p.add_argument("--dicom", type=Path, default=HERE / "data/vinbigdata-chest-xray-abnormalities-detection.zip")
    p.add_argument("--png", type=Path, default=HERE / "data/png512")
    p.add_argument("--out", type=Path, default=HERE / "ket_qua/tat_ca_15000")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--doi", action="store_true", help="chi doi anh roi dung")
    p.add_argument("--nhanh", action="store_true")
    p.add_argument("--folds", default="", help="chi chay cac phan nay, vd 0,1")
    p.add_argument("--gia", action="store_true", help="khong tai trong so ImageNet, chi de thu ma")
    z = p.parse_args()
    ids, Y, rid, nhom = nap_nhan(z.csv)
    print(pd.Series(nhom).value_counts().to_string(), flush=True)
    if z.doi:
        return doi_anh(ids, z)
    thieu = [i for i in ids if not (z.png / f"{i}.png").exists()]
    if thieu:
        raise SystemExit(f"Thieu {len(thieu)}/{len(ids)} anh PNG trong {z.png}; chay --doi truoc")
    z.out.mkdir(parents=True, exist_ok=True)
    fold = np.random.default_rng(0).permutation(len(ids)) % 5
    kq = z.out / "du_doan.npz"
    if kq.exists():
        old = np.load(kq)
        P = {k: old[k] for k in ("nen", "mem", "gop")}
    else:
        P = {k: np.full((len(ids), 3, 14), np.nan) for k in ("nen", "mem", "gop")}
    cac_fold = [int(x) for x in z.folds.split(",")] if z.folds else range(1 if z.nhanh else 5)
    for f in cac_fold:
        te, va = np.where(fold == f)[0], np.where(fold == (f + 1) % 5)[0]
        tr = np.where((fold != f) & (fold != (f + 1) % 5))[0]
        for h in range(3):
            kia = [r for r in range(3) if r != h]
            soft = Y[:, kia].mean(1)
            P["nen"][te, h] = soft[np.concatenate([tr, va])].mean(0)
            for ten, T in (("mem", soft), ("gop", (soft == 1).astype(np.float32))):
                print(f"fold {f} giau vi tri {h} kieu {ten}", flush=True)
                luu = z.out / "cache" / f"f{f}_v{h}_{ten}_s{z.size}_e{z.epochs}_b{z.batch}{'_gia' if z.gia else ''}.npz"
                if luu.exists():
                    zv, zt = (np.load(luu)[k] for k in ("zv", "zt"))
                else:
                    luu.parent.mkdir(exist_ok=True)
                    ck = luu.with_suffix(".dang_hoc.pt")
                    zv, zt = huan_luyen(ids, T, tr, va, te, z, 10 * f + h, ck)
                    tam = luu.with_name("tam.npz")
                    np.savez(tam, zv=zv, zt=zt)
                    tam.replace(luu)
                    ck.unlink(missing_ok=True)
                P[ten][te, h] = dung(zt, can_chinh(zv, soft[va]))
            tam = z.out / "tam_du_doan.npz"
            np.savez(tam, **P, ids=np.array(ids), Y=Y, rid=rid, nhom=nhom)
            tam.replace(kq)
    bao_cao(P, Y, rid, nhom, z.out)


def bao_cao(P, Y, rid, nhom, out):
    co = ~np.isnan(P["mem"]).any((1, 2))
    s = Y.sum(1)
    bd = np.repeat(((s > 0) & (s < 3))[:, None], 3, 1)  # o bat dong (chi de mo ta)
    L = {k: logloss(P[k], Y) for k in P}  # (N, 3, 14)

    def so(mask_anh, mask_o=None, ten=""):
        m = mask_anh[:, None, None] & co[:, None, None] & np.ones_like(bd)
        if mask_o is not None:
            m &= mask_o
        du = m.any((1, 2))
        if du.sum() < 20:
            return []
        E = {k: np.nanmean(np.where(m, L[k], np.nan)[du], (1, 2)) for k in L}
        r = []
        for a, b in (("mem", "gop"), ("gop", "nen"), ("mem", "nen")):
            d, lo, hi = boot(E[a] - E[b])
            r.append((ten, int(du.sum()), f"{a} - {b}", E[a].mean(), E[b].mean(), d, lo, hi))
        return r

    rows = []
    tat = np.ones(len(Y), bool)
    rows += so(tat, ten="tat ca")
    rows += so(tat, bd, ten="tat ca, chi o bat dong")
    for g in ("R8-R10 co benh", "bo ba khac co benh", "binh thuong"):
        rows += so(nhom == g, ten=f"nhom: {g}")
    t = pd.DataFrame(rows, columns="tap so_anh so_sanh a b hieu lo95 hi95".split())
    print("\nHieu AM la kieu dung truoc tot hon.\n", t.round(4).to_string(), flush=True)
    t.to_csv(out / "tong_hop.csv", index=False)

    # theo bac si bi giau: trung binh loss tren cac anh ma nguoi do bi giau
    r2 = []
    for r in sorted(set(rid.ravel()), key=lambda x: int(x[1:])):
        m = (rid == r) & co[:, None]
        i, h = np.where(m)
        E = {k: L[k][i, h].mean(1) for k in L}
        d, lo, hi = boot(E["mem"] - E["gop"])
        r2.append((r, len(i), int((Y[i, h].sum(1) > 0).sum()), E["nen"].mean(), E["gop"].mean(), E["mem"].mean(), d, lo, hi))
    t2 = pd.DataFrame(r2, columns="bac_si so_anh so_anh_co_benh nen gop mem mem_tru_gop lo95 hi95".split())
    print("\nTheo bac si bi giau\n", t2.round(4).to_string(), flush=True)
    t2.to_csv(out / "theo_bac_si.csv", index=False)


if __name__ == "__main__":
    main()
