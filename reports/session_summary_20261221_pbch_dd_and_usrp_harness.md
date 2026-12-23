# 세션 정리: PBCH DM-RS Delay-Doppler 시각화 · 보간 비교 · USRP n78 하네스 확정

- **일자**: 2026-12-21
- **대상**: 5G NR 초기 접속(SSB) PBCH DM-RS 채널 추정 (Phase 1 → USRP n78 Step 1 기준 확립)

---

## 1. 2D Grid 및 Delay-Doppler 시각화 기능 구축

- 기존에는 SSB 레이아웃(`gt_ssb_grid_layout.png`)과 GT 채널(`gt_sample_frames.png`)만 있었고, **실제 vs 추정 2D 비교 시각화**가 없었음.
- [`scripts/visualize_delay_doppler.py`](../scripts/visualize_delay_doppler.py) 추가:
  - 변환식: `H_dd = torch.fft.fftshift(torch.fft.ifft(torch.fft.fft(H_tf, dim=1), dim=2), dim=1)` (`H_tf` shape: `(B, M_symbols, N_subcarriers)`)
  - 생성 그림:
    - `reports/figures/delay_doppler_tdl_d_snr10.png`
    - `reports/figures/delay_doppler_tdl_b_snr10.png`
    - `reports/figures/tf_grid_time_avg_tdl_d_snr10.png` (Sym vs Subcarrier 2D Grid)
- 참고: 유니터리 변환(Parseval)이므로 `DD-NMSE`와 일반 Time-Frequency `NMSE`는 동일 값 → 표기를 `NMSE`로 통일.

---

## 2. 보간 방식 비교 및 평가 지표의 전환 (`Grid-720` → `PBCH-432`)

- **SNR 10 dB 비교** (`tdl_d_pbch_symbols_44000.pt` / `tdl_b_pbch_symbols_44000.pt`):

| 추정기 | TDL-D Grid-720 | TDL-D **PBCH-432** | TDL-B Grid-720 | TDL-B **PBCH-432** |
| :--- | :---: | :---: | :---: | :---: |
| LS (1D Interp) | `-10.62 dB` | **`-12.24 dB`** | `-7.94 dB` | **`-12.26 dB`** |
| LS (2D Interp) | `-12.04 dB` | **`-12.28 dB`** | `-12.05 dB` | **`-12.30 dB`** |
| LS (1D + SSS) | `-11.25 dB` | **`-12.25 dB`** | `-11.26 dB` | **`-12.28 dB`** |
| LS (2D + SSS) | `-12.12 dB` | **`-12.26 dB`** | `-12.13 dB` | **`-12.28 dB`** |
| OAI filt8 | `-10.52 dB` | **`-12.01 dB`** | `-7.89 dB` | **`-12.04 dB`** |
| OAI filt8 + 3-sym avg | `-14.47 dB` | **`-14.95 dB`** | `-15.07 dB` | **`-15.82 dB`** |
| LS (1D + 3-sym avg) | `-14.56 dB` | **`-15.10 dB`** | `-15.16 dB` | **`-15.99 dB`** |
| 2D-LMMSE (Plug-in) | `-19.58 dB` | **`-19.59 dB`** | `-18.82 dB` | **`-18.94 dB`** |
| A-MMSE | `-19.54 dB` | **`-19.55 dB`** | `-18.80 dB` | **`-18.90 dB`** |

- **핵심 결론 1**: `Grid-720`에서 보였던 LS 1D vs 2D/SSS 차이는 거의 전부 **SSS 구간(`k=56..182`) 내부 차이**였음. 실제 디코딩 대상인 **PBCH-432 RE 기준으로는 LS 4종이 모두 `-12.24 ~ -12.30 dB`로 동일**.
- **핵심 결론 2**: 평가 지표는 반드시 **`PBCH-432`**로 통일하고, SSS의 효용은 전역 결합 추정기(`2D-LMMSE / A-MMSE` 파일럿 확장)에서 별도 검증.
- **핵심 결론 3**: **`Gemini Decisions API` (`gemini-decision-1`)** 판정에서도 사전 보간 `LS (2D + SSS)` 720-RE 그리드를 ML 입력으로 확정하지 않는 것으로 결론 (`P(yes)=0.0369`, `choice=dmrs_only_144`).

---

## 3. 고속 환경 & 고SNR 검증 (3-sym avg Error Floor 확인)

- 데이터: `tdl_d_multitraj_fixedds_5000t.pt` + **USRP n78 Step 1 잔여 오차(`STO ±4 samples @ N_fft=512`, `CFO ±4.2°/sym`)**
- **PBCH-432 NMSE**:

| 추정기 | SNR 10 dB | SNR 20 dB | SNR 25 dB | SNR 30 dB |
| :--- | :---: | :---: | :---: | :---: |
| LS (1D Interp) | `-12.22 dB` | `-22.09 dB` | `-26.80 dB` | `-30.97 dB` |
| LS (1D + 3-sym avg) | `-15.22 dB` | `-21.13 dB` | `-22.21 dB` *(floor)* | `-22.62 dB` *(floor)* |
| OAI filt8 + 3-sym avg | `-15.07 dB` | `-21.13 dB` | `-22.27 dB` *(floor)* | `-22.70 dB` *(floor)* |
| **2D-LMMSE (Plug-in)** | **`-20.15 dB`** | **`-28.38 dB`** | **`-32.76 dB`** | **`-37.17 dB`** |

- 저SNR(`10 dB`)에서는 심볼 길이가 짧아(`3심볼 = 0.107 ms`) `3-sym avg` 노이즈 억제 이득이 크지만, **고SNR(`20 dB~`)에서는 도플러·잔여 CFO 위상 회전으로 `-22.6 dB` error floor** 발생.
- 따라서 `3-sym avg`를 self-supervised 타겟이나 모델 입력으로 쓰지 않고, **원본 역회전 DM-RS 파일럿 `r_p (= 파일럿 위치 H_ls, L=144 RE)`**를 그대로 모델 입력으로 유지.

---

## 4. USRP n78 SSB 하네스 및 `NRdump` 후처리 규칙 확정

- [`configs/usrp_n78_ssb_spec.json`](../configs/usrp_n78_ssb_spec.json) 생성 (`n78 / 3.5 GHz`, `SCS 30 kHz`, `N_FFT=512`, `f_s=15.36 MS/s`, `CP 72/88`, `SSB 240 SC`).
- [`src/data/scenarios.py`](../src/data/scenarios.py)에 Step 1 프리셋 추가:
  - `tdl_b_usrp_n78_step1` (`sto_max_samples=4.0`, `sto_n_fft=512`, `cfo_max_deg_per_sym=4.2`)
  - `tdl_d_usrp_n78_step1` (`sto_max_samples=4.0`, `sto_n_fft=512`, `cfo_max_deg_per_sym=4.2`)
- [`AGENTS.md`](../AGENTS.md)에 **`NRdump` 실측 후처리 파이프라인** 추가:
  1. `y_p` 추출 (`L=144 RE`, 심볼 1·2·3 각 `60, 24, 60`)
  2. $\hat{h}_{\mathrm{LS}} = r_p = y_p \cdot x_p^*$ (정규화 전 QPSK 위상 제거)
  3. 단일 스칼라 평균 전력 $P_{\mathrm{est}} = \frac{1}{L}\sum |r_p|^2$의 $\sqrt{P_{\mathrm{est}}}$로 `r_p`와 `y_d` 동시 정규화 (LLR 시 $\sigma^2$ 동일 스케일 정규화)
  - 개별 심볼/부반송파별 $|r_p|$ 정규화 **금지**.
