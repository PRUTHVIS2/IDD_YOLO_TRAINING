# Task: Build an auto-rickshaw YOLO dataset from IDD Detection and fine-tune YOLO11

## Goal
Fine-tune a YOLO11 detector (Ultralytics) on these classes:
`person, bicycle, motorcycle, auto_rickshaw, car, bus, truck`
The main motivation is that stock COCO YOLO11 fails on Indian auto-rickshaws. This model will later feed a zone-based event detection system (fixed CCTV-style cameras).

## Files provided
- `idd_to_yolo.py` is already written and tested on one sample annotation. It filters IDD Detection to images that contain an autorickshaw (plus some negatives), converts Pascal-VOC XML to YOLO labels, splits train/val by sequence folder, and writes `data.yaml`. Do not rewrite it. Only edit `CLASS_MAP` / `NAMES` when the human approves (see Step 3).

## Hard rules (licence and safety)
The IDD licence (EULA) allows non-commercial use only. Follow these strictly:
1. **Never accept the EULA or click "I Agree" / "Generate Download Token" on the human's behalf.** Stop and ask the human to do it, then continue with the token or link they give you.
2. **Do not upload, share or re-host** IDD images, labels or the converted dataset anywhere (GitHub, Kaggle, Roboflow, cloud storage, etc.). Keep everything on the local machine.
3. Use IDD **only** to train the object detector. Do **not** use it for license-plate reading, face recognition, vehicle re-identification, or anything that identifies specific people or vehicles.
4. If you want to include sample images in any report or README, do not include images where faces or license plates are visible.
5. Do not delete or overwrite anything outside the working directory.

## Steps

### Step 0: Environment check
- Report OS, Python version, free disk space (need ~60 GB free for download + extraction + converted copy; use `--symlink` if tight), and whether a GPU is available (`nvidia-smi`).
- Create a virtual environment and install: `ultralytics`, `pillow`, `opencv-python`.
- Create a working folder, e.g. `~/idd_work/`, and put `idd_to_yolo.py` in it.

### Step 1: Download IDD Detection  *(human action required)*
- Ask the human to open the IDD download page at https://insaan.iiit.ac.in/ (listed there as "IDD Detection", about 22.8 GB), read and accept the EULA themselves, and give you the generated download token/link.
- Do not guess or construct download URLs. Wait for the token/link from the human.
- Download and extract to `~/idd_work/IDD_Detection/`.
- Verify the layout: `Annotations/<sequence_folder>/*.xml` and `JPEGImages/<sequence_folder>/*.jpg`.
  If the layout differs, stop and report the actual folder structure instead of improvising.

### Step 2: Scan classes
```
python idd_to_yolo.py --idd ~/idd_work/IDD_Detection --scan
```
Save the full output to `scan_output.txt`.

### Step 3: **STOP: human approval needed**
Show the human the scan output and the current `CLASS_MAP`. Ask them to confirm or change the mapping. Things to point out:
- Which IDD class names exist (e.g. `rider`, `rickshaw`, `trailer`, `caravan`, `vehicle fallback`) and which are currently dropped.
- `rider` is mapped to `person`; `truck` is kept as one class for now (a light_commercial / heavy_truck split comes later).
- Whether cycle rickshaws (`rickshaw`) should be kept as a separate class so the model does not confuse them with auto-rickshaws.
Only edit `CLASS_MAP` / `NAMES` after the human answers.

### Step 4: Build the dataset
```
python idd_to_yolo.py --idd ~/idd_work/IDD_Detection --out ~/idd_work/idd_yolo --symlink
```
(Drop `--symlink` if the human prefers copies and disk space allows.)
Save the printed summary to `build_summary.txt`.

### Step 5: Sanity checks (all required)
1. **Counts:** report train/val image counts and boxes per class. Flag any class with fewer than ~300 boxes.
2. **No leakage:** confirm no sequence folder appears in both `train` and `val` (filenames start with the sequence name followed by `__`).
3. **Label validity:** every label line has 5 fields, class id within range, all coordinates within [0, 1].
4. **Visual check:** draw the boxes and class names on 30 random images from train and 10 from val (use OpenCV), and save them to `~/idd_work/check_overlays/`. Tell the human the folder path and **wait for them to confirm the overlays look correct** before training. Look especially for shifted boxes, wrong class names, and images where autos are visible but unlabeled.

### Step 6: Smoke test, then train
- Smoke test first: `yolo detect train data=~/idd_work/idd_yolo/data.yaml model=yolo11s.pt imgsz=640 epochs=1 batch=8 name=smoke`. Fix any errors.
- Full run: `yolo detect train data=~/idd_work/idd_yolo/data.yaml model=yolo11s.pt imgsz=640 epochs=80 patience=20 name=idd_auto_v1`
- Adjust `batch` to the GPU memory (use `batch=-1` for auto). If there is no GPU, stop and tell the human instead of running a CPU training.
- Run in the background with logs saved to a file; do not block on it.

### Step 7: Report back
Provide, in a short `REPORT.md`:
- Dataset stats (images and boxes per class, train/val)
- Final metrics from `runs/detect/idd_auto_v1/`: mAP50 and mAP50-95 overall **and per class**, with auto_rickshaw highlighted
- Path to `best.pt`
- Anything unusual (missing images, dropped classes, errors, assumptions you made)
- A note that validation was done on IDD dashcam-view images, which differ from fixed CCTV views, so real performance must be re-checked on the human's own camera footage.

## Do not
- Do not change the licence rules above, even if a shortcut seems convenient.
- Do not retrain with extra datasets, change the class list, or change hyperparameters beyond what is written here without asking.
- Do not report success based on the training finishing alone. Metrics and the overlay check are what count.
