# Dataset Documentation — NASA C-MAPSS FD002

## 1. Source & Citation
- **Dataset:** Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) Turbofan Engine Degradation Simulation Data Set
- **Subset:** `FD002`
- **Original Source:** NASA Ames Prognostics Center of Excellence (PCoE) — Prognostics Data Repository  
  URL: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#turbofan
- **Catalog Listing:** Data.gov — https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data
- **Citation:** A. Saxena, K. Goebel, D. Simon, and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, in Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO, Oct. 2008.
- **Acquisition Provenance:** Exact acquisition source and timestamp are logged in `data/raw/dataset_source.json`.

## 2. File Inventory (`data/raw/`)
1. `train_FD002.txt` — 53,759 rows × 26 columns (260 run-to-failure engine trajectories).
2. `test_FD002.txt` — 33,991 rows × 26 columns (259 truncated engine trajectories).
3. `RUL_FD002.txt` — 259 rows × 1 column (actual remaining useful life at the final observed cycle of each test engine, ranging from 6 to 194 cycles).

## 3. Column Schema
| Columns | Name | Description |
| --- | --- | --- |
| 1 | `unit_id` | Engine unit identifier (1–260 train, 1–259 test) |
| 2 | `cycle` | Operating time cycle (1-based contiguous integer sequence) |
| 3–5 | `setting_1`, `setting_2`, `setting_3` | Operational settings (altitude, Mach number, throttle resolver angle) |
| 6–26 | `sensor_1` – `sensor_21` | Multivariate engine sensor measurements |

## 4. Operating Conditions & Sensor Filtering
- **6 Operating Regimes:** Identified empirically from `(setting_1, setting_2, setting_3)` combinations: `0_0.00_100`, `10_0.25_100`, `20_0.70_100`, `25_0.62_60`, `35_0.84_100`, `42_0.84_100`.
- **Removed Sensors (4):** `sensor_1`, `sensor_5`, `sensor_18`, `sensor_19` — verified empirically to be constant within every operating regime (`within_regime_max_std <= 1e-6`).
- **Retained Sensors (17):** `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_10`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_16`, `sensor_17`, `sensor_20`, `sensor_21`.
