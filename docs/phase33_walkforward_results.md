# Phase 33 — Walk-Forward Per-Stock Results (5 NSE Stocks)

**Plot:** `experiments/phase33_vol_risk/plots/02_risk_variants_net_and_dd.png`

| Stock | Variant | Net Ret % | Max DD % | Profit Factor | Trades | Exposure % | Avg Notional (₹) | Stop Exits | Gap Loss (₹) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RELIANCE.NS` | `V1_FixedATR` | `-0.014%` | `1.025%` | `0.991` | `11` | `23.61%` | `11,096.40` | `4` | `571.12` |
| `RELIANCE.NS` | `V2_HistRV20_Size` | `-0.148%` | `0.781%` | `0.873` | `11` | `23.61%` | `7,997.53` | `4` | `428.34` |
| `RELIANCE.NS` | `V3_Ridge_Size` | `-0.081%` | `0.823%` | `0.930` | `11` | `23.61%` | `8,741.29` | `4` | `356.95` |
| `RELIANCE.NS` | `V4_Ridge_SizeAndStop` | `-0.507%` | `0.994%` | `0.550` | `10` | `23.18%` | `8,004.28` | `4` | `0.00` |
| `RELIANCE.NS` | `V5_ATRPct_Size` | `-0.117%` | **`0.686%`** | `0.892` | `11` | `23.61%` | `7,997.64` | `4` | `356.95` |
| `HDFCBANK.NS` | `V1_FixedATR` | `-0.885%` | `2.172%` | `0.660` | `13` | `22.28%` | `16,797.63` | `6` | `1,208.69` |
| `HDFCBANK.NS` | `V2_HistRV20_Size` | `-1.153%` | `2.178%` | `0.545` | `13` | `22.28%` | `15,573.22` | `6` | `1,183.42` |
| `HDFCBANK.NS` | `V3_Ridge_Size` | `-1.151%` | `2.169%` | `0.547` | `13` | `22.28%` | `15,935.51` | `6` | `1,170.35` |
| `HDFCBANK.NS` | `V4_Ridge_SizeAndStop` | `-1.293%` | **`2.149%`** | `0.484` | `13` | `22.28%` | `15,352.52` | `6` | `1,170.35` |
| `HDFCBANK.NS` | `V5_ATRPct_Size` | `-1.128%` | `2.177%` | `0.559` | `13` | `22.28%` | `16,080.05` | `6` | `1,208.69` |
| `INFY.NS` | `V1_FixedATR` | `-1.194%` | `1.218%` | `0.049` | `5` | `3.26%` | `11,665.38` | `2` | `0.00` |
| `INFY.NS` | `V2_HistRV20_Size` | `-1.065%` | **`1.079%`** | `0.055` | `5` | `3.26%` | `11,026.84` | `2` | `0.00` |
| `INFY.NS` | `V3_Ridge_Size` | `-1.135%` | `1.153%` | `0.045` | `5` | `3.26%` | `10,717.52` | `2` | `0.00` |
| `INFY.NS` | `V4_Ridge_SizeAndStop` | `-1.132%` | `1.146%` | `0.046` | `5` | `4.35%` | `10,398.25` | `2` | `0.00` |
| `INFY.NS` | `V5_ATRPct_Size` | `-1.065%` | **`1.079%`** | `0.055` | `5` | `3.26%` | `11,026.84` | `2` | `0.00` |
| `TCS.NS` | `V1_FixedATR` | `-0.431%` | `0.661%` | `0.589` | `6` | `10.33%` | `13,608.98` | `2` | `466.27` |
| `TCS.NS` | `V2_HistRV20_Size` | `-0.580%` | **`0.634%`** | `0.429` | `6` | `10.33%` | `12,058.38` | `2` | `466.27` |
| `TCS.NS` | `V3_Ridge_Size` | `-0.580%` | **`0.634%`** | `0.429` | `6` | `10.33%` | `12,058.38` | `2` | `466.27` |
| `TCS.NS` | `V4_Ridge_SizeAndStop` | `-0.580%` | **`0.634%`** | `0.429` | `6` | `10.33%` | `12,058.38` | `2` | `466.27` |
| `TCS.NS` | `V5_ATRPct_Size` | `-0.608%` | `0.662%` | `0.419` | `6` | `10.33%` | `13,092.06` | `2` | `466.27` |
| `ICICIBANK.NS` | *All variants* | `0.000%` | `0.000%` | `0.000` | `0` | `0.00%` | `0.00` | `0` | `0.00` |

> **Honesty Note:** Trade counts are small (`0–13` per stock, `35` total across the basket). `ICICIBANK.NS` generated `0` trades under the strict uncertainty gate. Results are exploratory/previously examined validation data, not untouched out-of-sample evidence.
