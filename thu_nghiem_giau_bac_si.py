"""Doan nhan cua bac si bi giau, tren anh chua thay (R8, R9, R10; 14 benh, muc anh).

Moi luot giau bac si h va 1 phan anh (fold): chi hoc nhan cua HAI bac si kia.
  nen  : tan suat tung benh cua hai bac si kia (khong xem anh)
  mem  : hoc ti le hai bac si neu benh (0, 0.5, 1)
  gop  : hoc nhan gop, ca hai cung neu moi tinh la co (giong cach bo hop le)
Ca 'mem' va 'gop' duoc can chinh xac suat tren phan anh val, dung nhan hai bac si kia.
Cham: log loss / Brier voi nhan that cua h. Khoang tin cay: bootstrap theo anh.
Neu TREN anh co bac si bat dong model cung hon 'nen' thi tin hieu khong chi den tu ca de.

  python thu_nghiem_giau_bac_si.py --png data/png512            (chay du, 30 mo hinh)
  python thu_nghiem_giau_bac_si.py --png data/png512 --nhanh    (chay thu, 1 fold)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = ["R8", "R9", "R10"]
EPS = 1e-4


def nap_nhan(csv):
    d = pd.read_csv(csv)
    a = d[d.class_id != 14]
    q = a.groupby("image_id").rad_id.agg(lambda s: set(s) == set(R))
    ids = sorted(q[q].index)
    pos = {x: i for i, x in enumerate(ids)}
    a = a[a.image_id.isin(pos)]
    Y = np.zeros((len(ids), 3, 14), np.float32)
    Y[a.image_id.map(pos), a.rad_id.map(R.index), a.class_id] = 1
    return ids, Y


def logloss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y):
    return (p - y) ** 2


def boot(diff, n=2000, seed=0):
    """diff: hieu loss theo anh. Tra ve trung binh va khoang 95%."""
    g = np.random.default_rng(seed)
    b = [diff[g.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return diff.mean(), *np.percentile(b, [2.5, 97.5])


def can_chinh(z, t):
    """Platt tung benh: sigmoid(a*z+b), toi uu Newton co phat nhe ve a=1, b=0."""
    out = []
    for c in range(z.shape[1]):
        w = np.array([1.0, 0.0])
        X = np.stack([z[:, c], np.ones(len(z))], 1)
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            g = X.T @ (p - t[:, c]) + (w - [1, 0])
            H = (X * (p * (1 - p))[:, None]).T @ X + np.eye(2)
            s = np.linalg.solve(H, g)
            w = w - np.clip(s, -2, 2)
            if np.abs(s).max() < 1e-6:
                break
        out.append(w)
    return np.array(out)


def dung(z, w):
    return 1 / (1 + np.exp(-np.clip(z * w[:, 0] + w[:, 1], -30, 30)))


class AnhNhan:
    """De ngoai ham: macOS/Windows can pickle lop nay cho cac tien trinh doc anh."""

    def __init__(self, idx, f, ids, T, png, size):
        self.idx, self.f, self.ids, self.T, self.png, self.size = idx, f, ids, T, png, size

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import torch
        from PIL import Image
        i = int(self.idx[k])
        im = Image.open(self.png / f"{self.ids[i]}.png").convert("RGB").resize((self.size, self.size))
        return self.f(im), torch.from_numpy(self.T[i])


def huan_luyen(ids, T, tr, va, te, z, seed, ck):
    """Tra ve logit tren val, test. Chon epoch theo loss val.
    Luu trang thai vao ck sau moi epoch; neu bi ngat thi chay lai se hoc tiep tu do."""
    import time
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import models, transforms as tf

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    norm = [tf.ToTensor(), tf.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    aug = tf.Compose([tf.RandomAffine(7, (0.04, 0.04), (0.95, 1.05)), tf.ColorJitter(0.15, 0.15), *norm])
    ev = tf.Compose(norm)

    def DS(idx, f):
        return AnhNhan(idx, f, ids, T, z.png, z.size)

    def don():
        if dev == "mps":
            torch.mps.empty_cache()

    def bo_nho():
        return f"{torch.mps.driver_allocated_memory() / 1e9:.1f} GB" if dev == "mps" else ""

    kw = dict(batch_size=z.batch, num_workers=z.workers, persistent_workers=False)
    n_buoc = len(tr) // z.batch
    # memory_efficient: tinh lai thay vi giu het trung gian -> cung ket qua, it bo nho hon
    if getattr(z, "mang", "densenet121") == "resnet50":
        net = models.resnet50(weights=None if z.gia else "IMAGENET1K_V2")
        net.fc = nn.Linear(net.fc.in_features, T.shape[1])
    else:
        net = models.densenet121(weights=None if z.gia else "IMAGENET1K_V1", memory_efficient=True)
        net.classifier = nn.Linear(net.classifier.in_features, T.shape[1])
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=max(1, z.epochs * n_buoc))
    bce = nn.BCEWithLogitsLoss()

    def doan(idx):
        net.eval()
        with torch.no_grad():
            out = np.concatenate([net(x.to(dev)).float().cpu().numpy() for x, _ in DataLoader(DS(idx, ev), **kw)])
        don()
        return out

    start, best, keep = 0, np.inf, None
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        start, best, keep = st["ep"], st["best"], st["keep"]
        print(f"    hoc tiep sau epoch {start}", flush=True)
    for ep in range(start, z.epochs):
        torch.manual_seed(seed * 1000 + ep)
        L = DataLoader(DS(tr, aug), shuffle=True, drop_last=True,
                       generator=torch.Generator().manual_seed(seed * 1000 + ep), **kw)
        net.train()
        t0 = time.time()
        for b, (x, y) in enumerate(L, 1):
            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                loss = bce(net(x.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
            sch.step()
            if b % 25 == 0 or b == 5:
                loss.item()
                s = (time.time() - t0) / b
                print(f"      buoc {b}/{n_buoc}  {s:.2f} s/buoc  con ~{s * (n_buoc - b) / 60:.0f} phut  bo nho {bo_nho()}", flush=True)
        don()
        zv = doan(va)
        l = logloss(1 / (1 + np.exp(-zv)), T[va]).mean()
        print(f"    epoch {ep + 1}/{z.epochs} val {l:.4f}  ({(time.time() - t0) / 60:.0f} phut)", flush=True)
        if l < best:
            best, keep = l, (zv, doan(te))
        tam = ck.with_name("tam_ck.pt")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                        ep=ep + 1, best=best, keep=keep), tam)
        tam.replace(ck)
    return keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=HERE / "data/train.csv")
    p.add_argument("--png", type=Path, default=HERE / "data/png512")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mang", choices=["densenet121", "resnet50"], default="densenet121")
    p.add_argument("--hop", action="store_true", help="them nhan hop: duong neu it nhat mot trong hai bac si danh dau")
    p.add_argument("--nhanh", action="store_true")
    p.add_argument("--gia", action="store_true", help="khong tai trong so ImageNet, chi de thu ma")
    z = p.parse_args()
    ids, Y = nap_nhan(z.csv)
    thieu = [i for i in ids if not (z.png / f"{i}.png").exists()]
    if thieu:
        raise SystemExit(f"Thieu {len(thieu)}/{len(ids)} anh PNG trong {z.png}")
    duoi = "" if z.mang == "densenet121" else f"_{z.mang}"
    ra = duoi + ("_hop" if z.hop else "")
    out = HERE / "ket_qua"
    out.mkdir(exist_ok=True)
    fold = np.random.default_rng(0).permutation(len(ids)) % 5

    P = {k: np.full((len(ids), 3, 14), np.nan) for k in ("nen", "mem", "gop") + (("hop",) if z.hop else ())}
    for f in range(1 if z.nhanh else 5):
        te, va = np.where(fold == f)[0], np.where(fold == (f + 1) % 5)[0]
        tr = np.where((fold != f) & (fold != (f + 1) % 5))[0]
        for h in range(3):
            kia = [r for r in range(3) if r != h]
            soft = Y[:, kia].mean(1)
            P["nen"][te, h] = soft[np.concatenate([tr, va])].mean(0)
            kieu = [("mem", soft), ("gop", (soft == 1).astype(np.float32))]
            if z.hop:
                kieu.append(("hop", (soft > 0).astype(np.float32)))
            for ten, T in kieu:
                print(f"fold {f} giau {R[h]} kieu {ten}", flush=True)
                luu = out / "cache" / f"f{f}_{R[h]}_{ten}_s{z.size}_e{z.epochs}_b{z.batch}{duoi}{'_gia' if z.gia else ''}.npz"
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
            np.savez(out / f"du_doan{ra}.npz", **P, ids=np.array(ids), Y=Y)
    bao_cao(P, Y).to_csv(out / f"giau_bac_si{ra}.csv", index=False)


def bao_cao(P, Y):
    co = ~np.isnan(P["mem"]).any((1, 2))
    y = Y[co]
    s = Y[co].sum(1)
    # o bat dong = anh x benh ma 3 bac si khong cung y (chon bang nhan that, chi de mo ta)
    bd = np.repeat(((s > 0) & (s < 3))[:, None], 3, 1)
    rows = []
    for tap, m in (("tat ca", np.ones_like(bd)), ("chi o bat dong", bd)):
        for ten, L in (("logloss", logloss), ("brier", brier)):
            E = {}
            for k in P:
                e = np.where(m, L(P[k][co], y), np.nan)
                du = m.any((1, 2))
                E[k] = np.nanmean(e[du], (1, 2))
            for a, b in (("mem", "nen"), ("gop", "nen"), ("mem", "gop"), ("hop", "nen"), ("mem", "hop"), ("hop", "gop")):
                if a not in P or b not in P:
                    continue
                d, lo, hi = boot(E[a] - E[b])
                rows.append((tap, ten, f"{a} - {b}", E[a].mean(), E[b].mean(), d, lo, hi))
    t = pd.DataFrame(rows, columns="tap diem so_sanh a b hieu lo95 hi95".split())
    print("\nHieu AM la kieu dung truoc tot hon; khoang 95% khong chua 0 moi dang tin.\n", t.round(4).to_string())
    return t


if __name__ == "__main__":
    main()
