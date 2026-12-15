# data_raw

Raw inputs are not committed. Only `01_labels_A` and `02_features_B` (and `15b`) need them; every other notebook runs from `data_processed/`.

| Folder | What to put here | Used by |
|---|---|---|
| `sdot/` | S-DoT hourly temperature CSV files for 3–30 August 2026 and the sensor location file (`.xlsx`) from Seoul Open Data Plaza (서울 열린데이터광장) | `01_labels_A` |
| `worldcover/` | `ESA_WorldCover_10m_2021_v200_N36E126_Map.tif` (downloaded automatically by `02_features_B`) | `02_features_B`, `15_model5_CNN_D`, `15b_cnn_test_pred_D` |
| `boundary/` | `seoul_gu.json` (downloaded automatically by `20_map_D`) | `20_map_D` |
