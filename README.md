# Predicting Seoul's night-time urban heat island from land cover

AICEE (AI for Civil & Environmental Engineering) 2026-2 term project · Team 14
Yeseul Kim (A) · Jeongjun Ahn (B) · Chaehyun Song (C) · Haeun Yoo (D)

We predict the urban heat island (UHI) intensity of Seoul neighborhoods, by day (13–16h) and at night (0–5h), from satellite land cover around each S-DoT temperature sensor. We test the models on five whole districts that were never used for training, and map night-time UHI on a 250 m grid.

**Main result (night, 151 test sensors in 5 unseen districts):** simple linear regression on green share (RMSE 0.659 °C) and regression kriging (0.675 °C) tie for best; both beat the Seoul-mean baseline (0.742 °C). By day, no model is distinguishable from the baseline.

## Quick start (Google Colab, nothing to download)

1. Open any notebook in `notebooks/` in Colab (File → Open notebook → GitHub → paste this repository URL).
2. Run all cells. The first cell clones this repository to `/content/AICEE_project_team14` and uses the data inside it, so no Google Drive is needed.

## Quick start (local)

```bash
git clone https://github.com/uhaeunn/AICEE_project_team14.git
cd AICEE_project_team14
pip install -r requirements.txt
cd notebooks
jupyter lab        # run the notebooks from inside notebooks/
```

The first cell of every notebook finds the repository root automatically (`..` from `notebooks/`). To run from somewhere else, set `AICEE_BASE=/path/to/AICEE_project_team14`.

## What runs from this repository alone

| Notebook | What it does | Needs raw data? | Approx. time (CPU) |
|---|---|---|---|
| `01_labels_A` | S-DoT hourly temperature → UHI intensity per sensor (`labels.csv`) | **Yes** (S-DoT CSV + sensor location xlsx) | minutes |
| `02_features_B` | Green / water / impervious share within 300 m and distance to the Han River (`features.csv`) | **Yes** (WorldCover tile, downloaded automatically) | minutes |
| `03_merge_split_C` | Merge, split by district (5 test districts), **final one-time test scoring**, paired bootstrap | No | ~5 min |
| `11_model1_linear_A` | Baseline (Seoul mean) + simple linear (green share) | No | seconds |
| `12_model2_multilinear_B` | Multiple linear + VIF check | No | seconds |
| `13_model3_RF_C` | Random forest | No | < 1 min |
| `14_model4_XGB_D` | XGBoost with nested district CV, SHAP | No | a few min |
| `15_model5_CNN_D` | CNN on 64×64 land-cover patches | Uses `patches_64px.npz` (included); WorldCover tile for patch figures | long on CPU (use a GPU runtime) |
| `15b_cnn_test_pred_D` | CNN predictions for the test sensors | **Yes** (WorldCover tile, to crop test patches) | minutes |
| `16_model6_MLP_A` | MLP with nested district CV | No | a few min |
| `17_model7_kriging_A` | Regression kriging (linear trend + Gaussian-process residuals) | No | a few min |
| `20_map_D` | Final 250 m night heat map (static PNG + interactive HTML) | No (grid features cached in `data_processed/`) | a few min |

**Run order:** `01 → 02 → 03 (sections 1–5) → 11 → 12 → 13 → 14 → 15 → 16 → 17 → 15b → 03 (section 6, final scoring) → 20`.
From this repository you can start at `03` or at any model notebook, because the processed data are included.

**CNN notebooks (`15`, `15b`): run `02` first.** Both read the WorldCover tile in `data_raw/worldcover/`, which is not committed; `02` downloads it. Without it the first cell stops with an `IndexError`. You can skip `15b`: its output `results/D_cnn_test_pred.csv` is already included, and `15b` stops on purpose (`이미 있음` assert) rather than overwrite it. To re-run it anyway, delete or rename that file first.

Do not run two notebooks at the same time: every model notebook appends to `results/cv_scores.csv`, and parallel runs can overwrite each other's rows.

## Data

| File | Rows | Content |
|---|---|---|
| `data_processed/labels_v2.csv` | 960 sensors | `sensor_id, gu, lat, lon, uhi_day, uhi_night` |
| `data_processed/features_v2.csv` | 960 sensors | `green_300, impervious_300, water_300, dist_han_m` |
| `data_processed/train_v2.csv` | 809 sensors | training set (20 districts) = labels + features |
| `data_processed/test_LOCKED_v2.csv` | 151 sensors | **not stored**; rebuilt automatically by the first cell from `labels_v2` + `features_v2` for the 5 test districts (Yongsan, Seongbuk, Seodaemun, Geumcheon, Gangdong) |
| `data_processed/grid_250m_features.csv` | 9,728 cells | land-cover inputs on the 250 m map grid |
| `data_processed/patches_64px.npz` | 809 | 64×64 three-channel land-cover patches for the CNN |
| `data_processed/labels.csv`, `features.csv`, `train.csv` | | first version (v1), kept for the history in `03`; superseded by `_v2` |

**Versions.** v1 used 961 sensors. We later found one sensor (OC3CL200256, Majang-dong) installed in a basement machine room, removed it, recomputed UHI intensity and re-ran every model (v2, 960 sensors). All reported results use v2.

**Test set.** During the project the test file was kept outside the shared folder so that no one could look at it before the single final scoring on 2026-12-11. After scoring, the same 151 rows are rebuilt from the public `labels_v2` + `features_v2`. Scores from that run are in `results/recorded/C_final_test_scores.csv`.

**Sources (both public).**
- S-DoT urban data sensors, Seoul Open Data Plaza (서울 열린데이터광장), hourly temperature, 3–30 August 2026, and the sensor location file. Place the downloaded CSV files and the location `.xlsx` in `data_raw/sdot/` to re-run `01`.
- ESA WorldCover 10 m 2021 v200, tile `N36E126` (Zanaga et al., 2022, CC BY 4.0). `02` downloads it to `data_raw/worldcover/` automatically.
- Seoul district boundaries: southkorea/seoul-maps (kostat 2013), downloaded by `20`.

Raw data are not committed (size and licence); see `data_raw/README.md`.

## Method in one paragraph

Target: UHI intensity = sensor temperature − median of all Seoul sensors at the same hour, averaged over 13–16h (day) and 0–5h (night). Inputs: green share, water share and distance to the Han River within 300 m (impervious share dropped, VIF 275–301 with green share). Validation: 20-fold leave-one-district-out cross-validation on 809 training sensors; hyperparameters chosen only inside the training districts (nested CV); the 151 sensors of five held-out districts scored once. Models: Seoul-mean baseline, simple linear, multiple linear, random forest, XGBoost, CNN, MLP, regression kriging. Shared scoring code is in `shared/evaluate.py`; land-cover features in `shared/landcover.py`.

## Repository layout

```
data_raw/          raw inputs (not committed; see data_raw/README.md)
data_processed/    processed tables used by all model notebooks
shared/            evaluate.py (CV, metrics, bootstrap), landcover.py (300 m shares, Han distance), repro.py (paths, test file)
notebooks/         01–03 data, 11–17 models, 20 map (letter = owner: A Yeseul, B Jeongjun, C Chaehyun, D Haeun)
models/            trained CNN weights used by 15b (other models are re-trained by their notebooks)
results/           written by the notebooks; results/recorded/ holds the scores from our own runs for comparison
```

## Reproducibility notes

- `RANDOM_STATE = 42` everywhere. We re-ran `11, 12, 13, 14, 16, 17, 03, 20` from a fresh copy of this repository (Python 3.13, pandas 3.0, scikit-learn 1.9, xgboost 3.4) and compared with `results/recorded/`:
  - Baseline, linear, multiple linear, RF and kriging: CV and test RMSE identical to three decimals (night test: baseline 0.742, LR 0.659, RK 0.675; LR − RK interval [−0.013, +0.043]).
  - XGBoost and MLP: within 0.001 °C in CV. Some grid settings score almost the same, so a different library version can pick a neighbouring setting (in our check: night XGBoost depth 1 · 200 trees instead of depth 2 · 100, test RMSE 0.700 instead of 0.704). Conclusions do not change.
  - Map (`20`): same length scale (1.74 km), same out-of-range share (14.1%).
- The CNN (`15`) depends on PyTorch, hardware and seeds; expect small differences. `03` reads the CNN test predictions from `results/D_cnn_test_pred.csv` (included), so the final scoring runs without re-training the CNN.
- Notebook outputs in this repository are from our own Colab runs.
- Generative-AI use is documented in the report appendix.
