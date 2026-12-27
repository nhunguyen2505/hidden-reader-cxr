"""Muc o vuong: giau 1 bac si (R8, R9, R10), hoc tu o vuong cua 2 bac si con lai, cham bang o vuong cua nguoi bi giau.

3 cach chuan bi nhan tu 2 bac si:
  dong_thuan : gop bang WBF, chi giu cum ca hai bac si cung khoanh   (giong 'gop' o muc anh)
  wbf_du     : gop bang WBF, giu ca cum chi mot nguoi khoanh         (cach pho bien tren Kaggle)
  giu_nguyen : khong gop, giu moi o cua ca hai bac si                 (giong 'mem' o muc anh)
Cham: mAP o IoU 0.4 (cach cham VinDr tren Kaggle), 14 benh, rieng tung bac si bi giau.
Khoang tin cay: bootstrap theo anh (cung mau anh cho moi cach -> so sanh cap).
Chia 5 phan giong thu nghiem muc anh. Phan anh test khong dung de hoc.

Kaggle (GPU, Internet ON):
  !pip -q install ultralytics==8.4.231 pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
  !python phat_hien_giau_bac_si.py --thu        (kiem tra nhanh ~10-15 phut)
  !python phat_hien_giau_bac_si.py --nhanh      (1 phan anh, 9 mo hinh)
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

R = ["R8", "R9", "R10"]
CACH = ("dong_thuan", "wbf_du", "giu_nguyen")
KG = Path("/kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection")
TREN_KAGGLE = Path("/kaggle/working").exists()


# ---------------- du lieu ----------------
def chon_anh(csv):
    d = pd.read_csv(csv)
    a = d[d.class_id != 14]
    q = a.groupby("image_id").rad_id.agg(lambda s: set(s) == set(R))
    ids = sorted(q[q].index)
    return ids, a[a.image_id.isin(ids)].reset_index(drop=True)


def doi_mot(img, src, out, size):
    """DICOM -> PNG vuong size x size. Tra ve (img, rong, cao) cua anh goc."""
    import pydicom
    from PIL import Image
    try:
        from pydicom.pixels import apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    if src.suffix == ".zip":  # tren Mac: doc thang tu file zip cuoc thi, khong can giai nen 150 GB
        import io
        import zipfile
        with zipfile.ZipFile(src) as zf:
            ds = pydicom.dcmread(io.BytesIO(zf.read(f"train/{img}.dicom")))
    else:
        ds = pydicom.dcmread(src / f"{img}.dicom")
    x = ds.pixel_array
    cao, rong = x.shape[:2]
    f = out / f"{img}.png"
    if not f.exists():
        x = apply_voi_lut(x, ds).astype(np.float32)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            x = x.max() - x
        lo, hi = np.percentile(x, [0.5, 99.5])
        x = (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(x).resize((size, size), Image.BILINEAR).save(f)
    return img, rong, cao


def chuan_bi_anh(ids, z):
    """Tao PNG va bang kich thuoc goc (can de doi toa do o vuong sang 0..1)."""
    z.png.mkdir(parents=True, exist_ok=True)
    kt = z.png / "kich_thuoc.csv"
    if kt.exists():
        s = pd.read_csv(kt)
        if set(ids) <= set(s.image_id) and all((z.png / f"{i}.png").exists() for i in ids):
            return s.set_index("image_id")
    t = time.time()
    with ProcessPoolExecutor(max(1, z.workers)) as ex:
        rows = list(ex.map(partial(doi_mot, src=z.dicom, out=z.png, size=z.size), ids, chunksize=8))
    s = pd.DataFrame(rows, columns=["image_id", "rong", "cao"])
    s.to_csv(kt, index=False)
    print(f"Doi {len(ids)} anh trong {(time.time() - t) / 60:.0f} phut", flush=True)
    return s.set_index("image_id")


# ---------------- WBF ----------------
def iou_mot(b, B):
    w = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    h = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    i = w * h
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i + 1e-12)


def wbf(B, rd, thr):
    """WBF cho 1 anh, 1 benh, moi o diem 1: o vao cum co IoU (voi o da gop) lon nhat > thr,
    o gop = trung binh cac o trong cum. Tra ve [(o_gop, tap_bac_si)]."""
    thu_tu = np.argsort(-(B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), kind="stable")
    cum, gop = [], []
    for i in thu_tu:
        if gop:
            o = iou_mot(B[i], np.array(gop))
            j = int(o.argmax())
            if o[j] > thr:
                cum[j].append(i)
                gop[j] = B[cum[j]].mean(0)
                continue
        cum.append([i])
        gop.append(B[i].astype(float))
    return [(gop[k], {rd[m] for m in cum[k]}) for k in range(len(cum))]


def tao_nhan(a, cach, thr):
    """a: o vuong cua 2 bac si (toa do 0..1). Tra ve DataFrame image_id, class_id, x1, y1, x2, y2."""
    c = ["x1", "y1", "x2", "y2"]
    if cach == "giu_nguyen":
        return a[["image_id", "class_id"] + c].copy()
    rows = []
    for (img, k), g in a.groupby(["image_id", "class_id"], sort=False):
        for b, ai in wbf(g[c].to_numpy(float), g.rad_id.to_numpy(), thr):
            if cach == "wbf_du" or len(ai) == 2:
                rows.append((img, k, *b))
    return pd.DataFrame(rows, columns=["image_id", "class_id"] + c)


def ghi_tap(thu_muc, ids, nhan, png):
    """Thu muc kieu YOLO: images/ (lien ket toi PNG), labels/ (cls xc yc w h)."""
    (thu_muc / "images").mkdir(parents=True, exist_ok=True)
    (thu_muc / "labels").mkdir(parents=True, exist_ok=True)
    g = {k: v for k, v in nhan.groupby("image_id")}
    for i in ids:
        l = thu_muc / "images" / f"{i}.png"
        if not l.exists():
            os.symlink((png / f"{i}.png").resolve(), l)
        dong = []
        if i in g:
            for k, x1, y1, x2, y2 in g[i][["class_id", "x1", "y1", "x2", "y2"]].to_numpy():
                dong.append(f"{int(k)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        (thu_muc / "labels" / f"{i}.txt").write_text("\n".join(dong))
    y = thu_muc / "data.yaml"
    y.write_text(f"path: {thu_muc.resolve()}\ntrain: images\nval: images\nnc: 14\nnames: {list(range(14))}\n")
    return y


# ---------------- hoc va doan ----------------
def hoc_va_doan(yaml, test_paths, luu, seed, z):
    from ultralytics import YOLO
    du_an = (z.out / "yolo").resolve()  # duong dan tuyet doi, neu khong YOLO tu luu vao runs/detect/...
    last = du_an / luu.stem / "weights" / "last.pt"
    ep = -1
    if last.exists():  # lan truoc bi dung giua chung -> hoc tiep tu vong da luu
        import torch
        ep = torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1)
    if ep >= 0:
        print(f"Hoc tiep {luu.stem} tu vong {ep + 1}", flush=True)
        m = YOLO(last)
        m.train(resume=True)
    else:
        m = YOLO(z.model)
        m.train(data=str(yaml), imgsz=z.imgsz, epochs=z.epochs, batch=z.batch, device=z.device, workers=z.workers,
                val=False, fliplr=0.0, seed=seed, project=str(du_an), name=luu.stem, exist_ok=True, plots=False,
                verbose=False, amp=not z.gia)
    m = YOLO(Path(m.trainer.save_dir) / "weights" / "last.pt")
    I, K, S, B = [], [], [], []
    for j in range(0, len(test_paths), 64):
        for r in m.predict(test_paths[j:j + 64], imgsz=z.imgsz, conf=0.001, iou=0.5, max_det=100,
                           device=z.device, verbose=False, stream=True):
            n = len(r.boxes)
            I.append(np.full(n, Path(r.path).stem))
            K.append(r.boxes.cls.cpu().numpy().astype(int))
            S.append(r.boxes.conf.cpu().numpy())
            B.append(r.boxes.xyxyn.cpu().numpy())
    tam = luu.with_name("tam.npz")
    np.savez(tam, img=np.concatenate(I), cls=np.concatenate(K), conf=np.concatenate(S), box=np.concatenate(B))
    tam.replace(luu)


# ---------------- cham ----------------
def khop(p, gt, thr=0.4):
    """Danh dau o doan dung (TP) theo kieu VOC: xet tu diem cao xuong, moi o that chi khop 1 lan."""
    tp = np.zeros(len(p["conf"]))
    da = {}
    for d in np.argsort(-p["conf"], kind="stable"):
        key = (p["img"][d], int(p["cls"][d]))
        g = gt.get(key)
        if g is None:
            continue
        o = iou_mot(p["box"][d], g)
        o[da.setdefault(key, np.zeros(len(g), bool))] = -1
        j = int(o.argmax())
        if o[j] >= thr:
            tp[d] = 1
            da[key][j] = True
    return tp


def ap(conf, tp, w, npos):
    if npos <= 0:
        return np.nan
    o = np.argsort(-conf, kind="stable")
    ctp = np.cumsum(tp[o] * w[o])
    cfp = np.cumsum((1 - tp[o]) * w[o])
    rec = np.concatenate([[0], ctp / npos, [1]])
    pre = np.concatenate([[0], ctp / np.maximum(ctp + cfp, 1e-12), [0]])
    pre = np.maximum.accumulate(pre[::-1])[::-1]
    i = np.where(rec[1:] != rec[:-1])[0]
    return float(((rec[i + 1] - rec[i]) * pre[i + 1]).sum())


def bao_cao(xong, a_goc, ids_test, z, n_boot=300):
    """xong: {(r, cach): file du doan}. Tinh mAP@0.4 theo bac si bi giau + bootstrap theo anh."""
    vi_tri = {i: n for n, i in enumerate(ids_test)}
    n = len(ids_test)
    rng = np.random.default_rng(0)
    W = np.ones((n_boot + 1, n))
    W[1:] = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]
    c = ["x1", "y1", "x2", "y2"]
    mAP, lop = {}, []
    for (r, cach), f in xong.items():
        g = a_goc[(a_goc.rad_id == r) & a_goc.image_id.isin(vi_tri)]
        gt = {(i, int(k)): v[c].to_numpy(float) for (i, k), v in g.groupby(["image_id", "class_id"])}
        p = dict(np.load(f))
        p["img"] = p["img"].astype(str)
        tp = khop(p, gt)
        pi = np.array([vi_tri[i] for i in p["img"]], int)
        gi = g.image_id.map(vi_tri).to_numpy()
        kq = np.full((n_boot + 1, 14), np.nan)
        for k in range(14):
            m = p["cls"] == k
            gk = gi[g.class_id.to_numpy() == k]
            if len(gk) == 0:
                continue
            for b in range(n_boot + 1):
                kq[b, k] = ap(p["conf"][m], tp[m], W[b, pi[m]], W[b, gk].sum())
        mAP[(r, cach)] = np.nanmean(kq, 1)
        lop.append(pd.Series(kq[0], name=f"{r} {cach}"))
    pd.concat(lop, axis=1).T.round(4).to_csv(z.out / "ap_theo_benh.csv")

    rows = []
    rs = sorted({r for r, _ in xong}, key=R.index)
    cs = [k for k in CACH if all((r, k) in mAP for r in rs)]
    for tap, nhom in [(r, [r]) for r in rs] + ([("trung binh", rs)] if len(rs) > 1 else []):
        M = {k: np.mean([mAP[(r, k)] for r in nhom], 0) for k in cs}
        for k in cs:
            rows.append((tap, k, "", M[k][0], np.nan, np.nan))
        for a_, b_ in (("wbf_du", "dong_thuan"), ("giu_nguyen", "dong_thuan"), ("giu_nguyen", "wbf_du")):
            if a_ in M and b_ in M:
                d = M[a_] - M[b_]
                rows.append((tap, f"{a_} - {b_}", "hieu", d[0], *np.percentile(d[1:], [2.5, 97.5])))
    t = pd.DataFrame(rows, columns=["tap", "cach", "loai", "mAP40", "lo95", "hi95"])
    t.to_csv(z.out / "o_vuong_giau_bac_si.csv", index=False)
    print(f"\nmAP@0.4 tren {n} anh test, cham theo bac si bi giau. Hieu DUONG: cach dung truoc tot hon;"
          " khoang 95% khong chua 0 moi dang tin.\n", t.round(4).to_string(), flush=True)


# ---------------- chinh ----------------
def main():
    p = argparse.ArgumentParser()
    HERE = Path(__file__).resolve().parent
    p.add_argument("--csv", type=Path, default=KG / "train.csv" if TREN_KAGGLE else HERE / "data/train.csv")
    p.add_argument("--dicom", type=Path, default=KG / "train" if TREN_KAGGLE
                   else HERE / "data/vinbigdata-chest-xray-abnormalities-detection.zip")
    p.add_argument("--png", type=Path, default=Path("/tmp/png1024") if TREN_KAGGLE else HERE / "data/png1024")
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/ket_qua_o_vuong") if TREN_KAGGLE
                   else HERE / "ket_qua/o_vuong")
    p.add_argument("--size", type=int, default=1024, help="kich thuoc PNG")
    p.add_argument("--imgsz", type=int, default=1024, help="kich thuoc anh khi hoc")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--device", default="0" if TREN_KAGGLE else "mps")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--wbf-iou", type=float, default=0.4)
    p.add_argument("--gio-toi-da", type=float, default=11.0 if TREN_KAGGLE else 1e6, help="dung bat dau mo hinh moi khi sap het gio Kaggle")
    p.add_argument("--nhanh", action="store_true", help="chi phan anh 1 (9 mo hinh)")
    p.add_argument("--folds", default="", help="chi chay cac phan nay, vd 1,2")
    p.add_argument("--thu", action="store_true", help="kiem tra nhanh: 150 anh, 1 vong, anh 640")
    p.add_argument("--gia", action="store_true", help="du lieu gia tren may: khong dung DICOM, khong tai trong so")
    z = p.parse_args()
    if z.thu:
        z.epochs, z.imgsz, z.nhanh = 1, 640, True
        z.out = z.out.with_name(z.out.name + "_thu")
    z.out.mkdir(parents=True, exist_ok=True)
    bat_dau = time.time()

    ids, a = chon_anh(z.csv)
    if z.thu:
        ids = ids[:150]
        a = a[a.image_id.isin(ids)]
    print(f"{len(ids)} anh co ca R8, R9, R10", flush=True)
    kt = pd.read_csv(z.png / "kich_thuoc.csv").set_index("image_id") if z.gia else chuan_bi_anh(ids, z)
    a = a.join(kt, on="image_id")
    a["x1"], a["x2"] = a.x_min / a.rong, a.x_max / a.rong
    a["y1"], a["y2"] = a.y_min / a.cao, a.y_max / a.cao
    a[["x1", "y1", "x2", "y2"]] = a[["x1", "y1", "x2", "y2"]].clip(0, 1)

    fold = np.random.default_rng(0).permutation(len(ids)) % 5  # giong thu nghiem muc anh
    ids = np.array(ids)
    tg_mo_hinh = []
    cac_fold = [int(x) for x in z.folds.split(",")] if z.folds else range(1 if z.nhanh else 5)
    for f in cac_fold:
        te, tr = ids[fold == f], ids[fold != f]
        test_paths = [str(z.png / f"{i}.png") for i in te]
        xong = {}
        for h, r in enumerate(R):
            hai = a[(a.rad_id != r) & a.image_id.isin(set(tr))]
            for cach in CACH:
                luu = z.out / f"f{f}_{r}_{cach}_i{z.imgsz}_e{z.epochs}.npz"
                if not luu.exists():
                    con = z.gio_toi_da * 3600 - (time.time() - bat_dau)
                    if tg_mo_hinh and con < 1.2 * max(tg_mo_hinh):
                        print(f"Sap het gio, dung truoc fold {f} giau {r} {cach}. Chay lai se lam tiep.", flush=True)
                        break
                    t = time.time()
                    nhan = tao_nhan(hai, cach, z.wbf_iou)
                    print(f"fold {f} giau {r} kieu {cach}: {len(nhan)} o vuong de hoc", flush=True)
                    yaml = ghi_tap(z.out / "tap" / luu.stem, tr, nhan, z.png)
                    hoc_va_doan(yaml, test_paths, luu, 100 * f + 10 * h + CACH.index(cach), z)
                    tg_mo_hinh.append(time.time() - t)
                    print(f"  xong sau {tg_mo_hinh[-1] / 60:.0f} phut (da chay {(time.time() - bat_dau) / 3600:.1f} gio)",
                          flush=True)
                xong[(r, cach)] = luu
            else:
                continue
            break
        if xong:
            bao_cao(xong, a, list(te), z)
            import shutil  # giu bao cao rieng tung phan, lan sau khong de len
            for ten in ("o_vuong_giau_bac_si.csv", "ap_theo_benh.csv"):
                shutil.copy(z.out / ten, z.out / f"f{f}_{ten}")


if __name__ == "__main__":
    main()
