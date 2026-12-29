# Hidden-reader evaluation of label fusion on VinDr-CXR

Code for the paper *Disagreement Is Information: A Hidden-Reader Evaluation of Label Fusion for Multi-Reader Chest X-Ray Classification and Detection* (manuscript in preparation).

One radiologist is hidden, a model is trained on the labels of the other two only, and it is scored against the hidden radiologist on unseen images (5 folds).

- **Image level:** all 15,000 VinDr-CXR training images and all 17 radiologists, 14 findings.
- **Box level:** the 4,146 training images on which radiologists R8, R9 and R10 each marked at least one finding (3 hidden readers × 3 label sets × 5 folds = 45 detectors).

## Data

VinDr-CXR is distributed by PhysioNet under a data use agreement. **No images, labels or derived files are included in this repository.** Obtain the data yourself (PhysioNet, or the Kaggle competition *VinBigData Chest X-ray Abnormalities Detection*) and place `train.csv` in `data/` and the training DICOMs in a folder of your choice.

## Scripts

| Script | What it does |
|---|---|
| `phan_tich_bat_dong.py` | Inter-reader statistics (prevalence, Cohen's κ, box counts); needs only `train.csv` |
| `doi_anh.py` | DICOM → PNG conversion (512 px for classification, 1024 px for detection) |
| `thu_nghiem_15000.py` | Image level, all 15,000 images and 17 readers: prior / consensus / soft labels, scored against the hidden reader |
| `thu_nghiem_giau_bac_si.py` | Image level, R8–R10 images: prior / consensus / soft labels from two readers, scored against the hidden reader (DenseNet-121, or ResNet-50 with `--mang resnet50`; `--hop` adds union labels; log loss) |
| `thu_nghiem_rieng_bac_si.py` | Image level, R8–R10 images: majority-of-three / soft-of-three / reader-specific heads, cross-reader matrix |
| `phat_hien_giau_bac_si.py` | Box level: consensus WBF / all WBF / no fusion from two readers, scored against the hidden reader (YOLOv8s, mAP@0.4) |
| `gop_o_vuong.py` | Box level: pools the predictions of the five folds and computes mAP@0.4 with 1,000 image-level bootstrap resamples |
| `auc_ap.py` | Image level: AUC and AP of the saved predictions, overall and per finding, with 1,000 image-level bootstrap resamples |
| `phan_tich_them.py` | Number of training boxes, mAP at IoU 0.3–0.6, and correlation of the cost of consensus with prevalence and Cohen's κ |
| `ve_hinh.py` | The four figures of the paper |

The training scripts have `--help`; `--nhanh` runs a single fold. Variable names and comments are in Vietnamese: `gop` = consensus, `hop` = union, `mem` = soft, `rieng` = reader-specific, `nen` = prior, `dong_thuan` = consensus WBF, `wbf_du` = all WBF, `giu_nguyen` = no fusion.

## Usage

```bash
pip install -r requirements.txt
python phan_tich_bat_dong.py
python doi_anh.py --csv data/train.csv --dicom PATH/TO/train --out data/png512 --size 512
python thu_nghiem_giau_bac_si.py
python thu_nghiem_giau_bac_si.py --mang resnet50           # second architecture
python thu_nghiem_giau_bac_si.py --hop                     # adds union labels
python thu_nghiem_15000.py --doi --dicom PATH/TO/competition.zip   # converts the remaining images to 512 px PNG
python thu_nghiem_15000.py
python thu_nghiem_rieng_bac_si.py
python phat_hien_giau_bac_si.py --dicom PATH/TO/train      # converts to 1024 px PNG on first run
python gop_o_vuong.py                                      # after all 45 detectors are trained
python auc_ap.py                                           # after the image-level runs
python phan_tich_them.py                                   # after gop_o_vuong.py and auc_ap.py
python ve_hinh.py
```

Folds: `np.random.default_rng(0).permutation(n) % 5` over the sorted image ids. Detection was trained on an Apple M5 Pro (`--device mps`); use `--device 0` on CUDA.

## License

MIT (see `LICENSE`).
