"""Doi DICOM -> PNG 512x512, chi 4.146 anh benh do R8, R9, R10 cung doc.
Chay tren Kaggle hoac may co anh goc. Can: pip install pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg pillow pandas
  python doi_anh.py --csv train.csv --dicom THU_MUC_CHUA_DICOM --out png512
Doi het anh cho bai bao (chay rieng cho train va test), vi du 1024:
  python doi_anh.py --tat-ca --dicom .../train --out png1024/train --size 1024
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd


def chon_anh(csv):
    d = pd.read_csv(csv)
    a = d[d.class_id != 14]
    q = a.groupby("image_id").rad_id.agg(lambda s: set(s) == {"R8", "R9", "R10"})
    return sorted(q[q].index)


def doi(img, src, out, size):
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
        ds = pydicom.dcmread(src / f"{img}.dicom")
        x = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            x = x.max() - x
        lo, hi = np.percentile(x, [0.5, 99.5])
        x = (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(x).resize((size, size), Image.BILINEAR).save(f)
    except Exception as e:
        return f"{img}: {e}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="train.csv")
    p.add_argument("--dicom", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("png512"))
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--tat-ca", action="store_true", help="doi moi anh trong --dicom (train hoac test)")
    p.add_argument("--workers", type=int, default=4)
    z = p.parse_args()
    z.out.mkdir(parents=True, exist_ok=True)
    ids = sorted(f.stem for f in z.dicom.glob("*.dicom")) if z.tat_ca else chon_anh(z.csv)
    with ProcessPoolExecutor(z.workers) as ex:
        loi = [e for e in ex.map(partial(doi, src=z.dicom, out=z.out, size=z.size), ids, chunksize=8) if e]
    print(f"Can {len(ids)} anh, co {len(list(z.out.glob('*.png')))}, loi {len(loi)}")
    print("\n".join(loi[:10]))
