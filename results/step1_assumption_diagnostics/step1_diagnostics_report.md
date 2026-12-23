# USRP n78 Step 1 Assumption Diagnostics Report

- **Datasets**: `tdl_b_usrp_n78_step1` & `tdl_d_usrp_n78_step1` (Train 12k / Val 4k / Test 4k, CRN, stratified `v = PCI % 4`)
- **Headline Metrics**: `PBCH-432 NMSE (dB)` across all 9 SNRs; `PBCH Polar SCL-8 BLER (CRC-24C)` for SNR ∈ `[-8, 5] dB` (10, 20 dB NMSE-only).

## Steps A, B, D — TDL-B (NLOS) (`tdl_b_usrp_n78_step1`)

| Step | Method | SNR @ 1% BLER (dB) | NMSE @ -6 dB | NMSE @ 0 dB | NMSE @ 10 dB | NMSE @ 20 dB |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| A | In-Domain 2D-LMMSE | -5.74 | -7.07 | -11.47 | -19.64 | -28.07 |
| A | Pooled 2D-LMMSE | -5.48 | -6.93 | -11.29 | -19.35 | -27.93 |
| A | Cross-Scenario 2D-LMMSE | -3.33 | -5.53 | -8.67 | -16.26 | -25.42 |
| A | LS (1D + 3sym avg) | -3.93 | -0.06 | -6.04 | -15.71 | -23.39 |
| A | OAI filt8 + 3sym avg | -3.90 | 0.01 | -5.97 | -15.66 | -23.44 |
| B | Scenario + STO/CFO Cond Oracle | -5.94 | -8.06 | -12.38 | -20.88 | -29.90 |
| B | Pooled + STO/CFO Cond Oracle | -5.93 | -7.81 | -12.16 | -20.62 | -29.65 |
| D | W_all_snr (Single) | -5.70 | -6.67 | -11.36 | -15.24 | -15.92 |
| D | Pilot-est 9-Bank | -5.71 | -7.05 | -11.46 | -19.49 | -26.00 |
| D | Pilot-est 3-Bank {-6,0,10} | -5.74 | -7.07 | -11.47 | -19.60 | -26.06 |

## Steps A, B, D — TDL-D (LOS) (`tdl_d_usrp_n78_step1`)

| Step | Method | SNR @ 1% BLER (dB) | NMSE @ -6 dB | NMSE @ 0 dB | NMSE @ 10 dB | NMSE @ 20 dB |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| A | In-Domain 2D-LMMSE | -7.19 | -8.64 | -13.17 | -20.55 | -28.73 |
| A | Pooled 2D-LMMSE | -7.04 | -8.04 | -12.19 | -19.66 | -28.19 |
| A | Cross-Scenario 2D-LMMSE | -6.53 | -7.21 | -11.18 | -17.99 | -26.65 |
| A | LS (1D + 3sym avg) | -4.73 | -0.02 | -5.88 | -14.37 | -18.45 |
| A | OAI filt8 + 3sym avg | -4.73 | 0.05 | -5.81 | -14.32 | -18.45 |
| B | Scenario + STO/CFO Cond Oracle | -7.77 | -12.29 | -15.91 | -22.33 | -30.27 |
| B | Pooled + STO/CFO Cond Oracle | -7.70 | -10.22 | -13.77 | -21.08 | -29.59 |
| D | W_all_snr (Single) | -7.56 | -8.40 | -13.05 | -16.81 | -17.46 |
| D | Pilot-est 9-Bank | -7.19 | -8.63 | -13.17 | -20.35 | -26.08 |
| D | Pilot-est 3-Bank {-6,0,10} | -7.19 | -8.64 | -13.17 | -20.55 | -26.08 |

## Step C — Single-Snapshot (144-RE) Phase-Invariant Feature Probes

- **Multi-SNR Ridge `snr_db` MAE**: Set 1 (Mag-only) = **2.076 dB**, Set 2 (Delay Spec + Rel Phase) = **2.085 dB**

| SNR (dB) | Set 1 Profile Acc (%) | Set 2 Profile Acc (%) | Set 1 STO RMSE (samples) | Set 2 STO RMSE (samples) |
| :---: | :---: | :---: | :---: | :---: |
| -8.0 | 64.52 | 69.59 | 2.2963 | 1.1949 |
| -6.0 | 71.37 | 73.85 | 2.2949 | 1.1015 |
| -4.0 | 78.41 | 77.58 | 2.2955 | 1.0188 |
| -2.0 | 83.43 | 80.86 | 2.2953 | 0.9782 |
| 0.0 | 87.60 | 84.34 | 2.2962 | 0.9279 |
| 2.0 | 90.46 | 86.99 | 2.2941 | 0.9011 |
| 5.0 | 93.07 | 89.52 | 2.2957 | 0.8797 |
| 10.0 | 94.77 | 92.21 | 2.2949 | 0.8456 |
| 20.0 | 95.46 | 93.55 | 2.2948 | 0.8273 |
