# Phase 34 — Directional Model Refinement (`1d`, `3d`, `5d`, `10d`)

**Features:** `A_orig5`. **Target:** 3-class `SELL / HOLD / BUY` (`±0.50%` net band). **Evaluation:** 5-stock NSE mean, strict maturity-purged chronological splits. CatBoost excluded.  
**Plot:** `experiments/phase34_refinement/plots/01_dir5_log_loss.png`

## 5-Session Horizon Summary (Primary)

| Model | Bal Acc ↑ | Macro F1 ↑ | Log Loss ↓ | Brier ↓ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `XGB_reg_strong` *(depth 2, L1=1.5, L2=4)* | `0.3500` | `0.3069` | **`1.0253`** | `0.6229` | `0.0642` |
| `MLP_reg` *(24×12, α=1.0)* | `0.3467` | `0.2994` | `1.0266` | **`0.6192`** | **`0.0398`** |
| `HistGB_shallow` *(depth 2, L2=2)* | `0.3565` | `0.3098` | `1.0499` | `0.6384` | `0.0913` |
| `XGB_base` *(prod baseline)* | `0.3591` | `0.3157` | `1.0588` | `0.6436` | `0.0940` |
| **`ExtraTrees_bal`** | **`0.3665`** | **`0.3238`** | `1.1020` | `0.6692` | `0.0500` |
| `RandomForest_bal` | `0.3491` | `0.3146` | `1.1157` | `0.6780` | `0.0910` |
| `LogReg_balanced` | `0.3311` | `0.2903` | `1.1193` | `0.6806` | `0.0935` |

## Cross-Horizon Highlights
- **1-session:** `ExtraTrees_bal` top Bal Acc (`0.3656`); `XGB_reg_strong` top Log Loss (`1.0508`).
- **3-session:** `ExtraTrees_bal` top Bal Acc (**`0.3816`**, Macro F1 `0.3542`, ECE `0.0378`); `XGB_reg_strong` top Log Loss (`1.0581`).
- **10-session:** `ExtraTrees_bal` top Bal Acc (`0.3707`); `XGB_reg_strong` lowest overall Log Loss (**`0.9892`**, Brier **`0.6095`**).

## Takeaway
Stronger regularization (`XGB_reg_strong`) consistently slashes log loss across all horizons (`1.0588 → 1.0253` at `5d`, `1.0466 → 0.9892` at `10d`), while class-balanced `ExtraTrees_bal` achieves the highest balanced accuracy (`0.3665–0.3816`). However, none of these alone establishes tradable net-of-cost directional alpha.
