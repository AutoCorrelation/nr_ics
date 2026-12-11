# OAI SSB (PSS/SSS ~ 채널 추정 직전) MATLAB 이식 안내 프롬프트

OpenAirInterface 5G (`oai5g`) UE 수신단의 SSB 초기 탐색 파이프라인 중 **PSS 생성/탐색 → FFO 추정/보상 → OFDM 복조 → SSS 검출/잔여 CFO 추정 → PBCH DM-RS 가설 탐색 및 정렬**까지—즉 **PBCH 채널 추정(`nr_pbch_channel_estimation`) 호출 직전 단계**—를 MATLAB Simulator로 이식할 때 사용하는 프롬프트입니다.

---

```markdown
# 목표
OpenAirInterface 5G (OAI) UE 수신단의 SSB 초기 탐색 파이프라인 중 **PSS 생성/탐색 → FFO 추정/보상 → OFDM 복조 → SSS 검출/잔여 CFO 추정 → PBCH DM-RS 가설 탐색 및 정렬**까지—즉 **PBCH 채널 추정(`nr_pbch_channel_estimation`) 호출 직전 단계**—를 **MATLAB Simulator**로 충실히 이식하라.

---

## 1. 구현 범위 및 인터페이스 명세

### 1.1 구현할 최상위 함수
`[out] = oai_ssb_pre_ce_sync(rxdata, cfg)`

- **입력 `rxdata`:** 시간영역 복소 수신 IQ 배열 `[nb_antennas_rx x rxdata_size]` (e.g., 20 ms 버퍼 또는 1 프레임 이상; OAI 기준 `int16` I/Q 또는 `complex double`)
- **입력 `cfg` (OAI `NR_DL_FRAME_PARMS` 및 `nr_ssb_search_params_t` 대응):**
  - `dl_CarrierFreq` (Hz, 예: `3450000000` 또는 phase rotation 비활성 시 `0`)
  - `mu` (numerology, 예: `1` -> SCS `30000` Hz)
  - `N_RB_DL` (예: `51` or `106`), `threequarter_fs` (`0` or `1`)
  - `ofdm_offset_divisor` (기본 `8`)
  - `ssb_start_subcarrier` (`ssbFirstSC`, SSB 시작 부반송파 오프셋)
  - `Lmax` (`4` or `8`), `apply_freq_offset` (bool), `fo_flag` (bool), `target_nid_cell` (`-1`이면 전수 탐색)
  - `initial_fo` (초기 주파수 오프셋, Hz)
- **OAI 파생 파라미터 계산 (`nr_set_scs_parameters` 규약):**
  - `N_FFT = 512`; `while N_FFT < N_RB_DL * 12, N_FFT = N_FFT * 2; end`
  - `threequarter_fs == 1`이면 `threeq = N_FFT * 3 / 4`; `threeq < N_RB_DL * 12`이면 `N_FFT = threeq * 2`, 아니면 `N_FFT = threeq`
  - `sampling_rate = N_FFT * 15000 * 2^mu` (OAI `samples_per_subframe * 1000`과 일치)
  - `first_carrier_offset = N_FFT - (N_RB_DL * 12 / 2)`
  - `nb_prefix_samples = N_FFT * 9 / 128`
  - `nb_prefix_samples0 = N_FFT * (9 + 2^mu) / 128`
- **출력 `out` (채널 추정 단계에 그대로 넘길 구조체):**
  - `cell_detected` (bool)
  - `nid2` (`0..2`), `nid1` (`0..335`), `nid_cell` (`nid2 + 3 * nid1`)
  - `sync_pos` (0-based PSS 심볼 시작 샘플 인덱스), `ssb_time_offset = sync_pos - nb_prefix_samples`
  - `freq_offset_pss` (Hz), `freq_offset_sss` (Hz), `freq_offset_total = initial_fo + freq_offset_pss + freq_offset_sss`
  - `rxdataF_ssb` (`[4 x nb_antennas_rx x N_FFT]`: FFT-shifted 및 위상 보상된 SSB 4심볼 주파수 그리드; 심볼 `1=PSS, 2=PBCH0, 3=SSS+PBCH1, 4=PBCH2` (1-based))
  - `best_ssb`: `N_L * N_hf`개 PBCH DM-RS 가설(`i_ssb`, `n_hf`, `metric`)의 `metric` 내림차순 정렬 테이블
  - `pbch_dmrs_ref` (선택): `best_ssb` 각 가설의 Gold 시퀀스 / 144개 QPSK 공액 파일럿

---

## 2. OAI 단계별 정확 동작 명세 (MATLAB 1-based 인덱싱 변환 주의)

### Step 0. 초기 오프셋 보상 (`nr_scan_ssb`)
- `cfg.initial_fo != 0`이면 탐색 전 전체 `rxdata`에 `compensate_freq_offset(rxdata, initial_fo, sampling_rate)` 적용:
  `rx(:, n) = rx(:, n) * exp(-1j * 2*pi * offset_hz * (n-1) / sampling_rate)` (`n = 1..rxdata_size`)

### Step 1. 시간영역 PSS 기준 신호 생성 (`generate_pss_nr` + `generate_pss_nr_time`)
- 3GPP TS 38.211 §7.4.2.2 m-시퀀스 (`LENGTH_PSS_NR = 127`):
  - 초기값 `x(1:7) = [0 1 1 0 1 1 1]`, `x(i+7) = mod(x(i+4) + x(i), 2)` (`i = 1..120`)
  - `nid2 = 0, 1, 2`에 대해 `d_pss(n+1) = 1 - 2 * x(mod(n + 43*nid2, 127) + 1)` (`n = 0..126`)
- **OAI 주파수 버퍼 배치 및 IDFT 규약 (매우 중요):**
  - 0-based 부반송파 시작 인덱스: `k0 = mod(first_carrier_offset + ssb_start_subcarrier + 56, N_FFT)` (`PSS_SSS_SUB_CARRIER_START = 56`)
  - 길이 `N_FFT`의 0으로 초기화된 스펙트럼 `synchroF`에 `k = mod(k0 + (0:126), N_FFT)` 위치로 `d_pss`를 실수부로 배치 (OAI 고정소수점에서는 `(2^12 - 1) = 4095` 스케일)
  - OAI `idft(..., 1)`는 정규화 factor `sqrt(N_FFT)`를 가지므로 MATLAB에서는 `pssTime = ifft(synchroF) * sqrt(N_FFT)`에 대응 (unshifted IDFT 입력 규약 확인 필수)

### Step 2. 시간영역 PSS 슬라이딩 상관 및 FFO 추정 (`pss_search_time_nr`)
- **탐색 스텝:** `PSS_STEP = 4` 샘플 간격 (`start = 0, 4, 8, ...`, `trials = floor((rxdata_size - N_FFT)/4) + 1`).
- **상관 메트릭:** 각 `nid2`(`target_nid_cell != -1`이면 해당 `nid2`만)와 각 `start`에 대해
  $$\text{corr}(n) = \sum_{a=1}^{N_{\text{rx}}} \left|\sum_{m=0}^{N_{\text{FFT}}-1} \text{pssTime}_{\text{nid2}}(m)^* \cdot \text{rx}(a, \text{start}+m)\right|^2$$
- **검출 판정 (`PSS_THRESHOLD = 5`):**
  - `avg = sum(corr) / (trials * nb_antennas_rx)`
  - `peak_val = max(corr) / nb_antennas_rx`, 피크 위치 `peak_pos` (0-based)
  - `pss_found = (peak_pos >= nb_prefix_samples) && (peak_val > 5 * avg)`
- **PSS FFO 추정 (`fo_flag == true && pss_found`):**
  - 첫 번째 안테나 `rx(1, peak_pos : peak_pos + N_FFT - 1)`를 **전반부(`N_FFT/2`)**와 **후반부(`N_FFT/2`)**로 나누어 각각 `pssTime` 해당 구간과 내적(`r1`, `r2`):
    - $r_1 = \sum_{m=0}^{N_{\text{FFT}}/2-1} \text{pssTime}(m)^* \cdot \text{rx}(1, \text{peak\_pos}+m)$
    - $r_2 = \sum_{m=N_{\text{FFT}}/2}^{N_{\text{FFT}}-1} \text{pssTime}(m)^* \cdot \text{rx}(1, \text{peak\_pos}+m)$
    - `freq_offset_pss = scs * atan2(imag(conj(r1)*r2), real(conj(r1)*r2)) / pi` (반올림하여 Hz 단위 정수 처리 여부 옵션화)
- 3개의 `nid2` 결과를 `peak_val` 내림차순으로 정렬(`cmp_pss_peak`) 후 `success == true`인 후보를 순회.

### Step 3. PSS CFO 시간영역 보상 (`nr_search_ssb_common`)
- 각 PSS 후보 루프에서 `ssb_time_offset = sync_pos - nb_prefix_samples`.
- 버퍼 경계 검사: `ssb_time_offset + 4 * (N_FFT + nb_prefix_samples) >= rxdata_size`이면 실패(`false`) 반환.
- `apply_freq_offset && freq_offset_pss ~= 0`이면 `compensate_freq_offset(rxdata, f_off_to_comp)` 적용 (`rxdata` 전체에 대해 `-freq_offset_pss` 회전; 만약 이전 PSS 후보가 실패해 다음 후보로 넘어간 경우 이전 회전분을 되돌린 뒤 새 후보의 오프셋을 적용하는 누적 변수 `f_off_to_comp` 로직 반영).

### Step 4. SSB 4심볼 OFDM 복조 및 2종 위상 보상 (`do_time_to_freq`)
SSB 심볼 `symb = 0, 1, 2, 3` (`0=PSS, 1=PBCH, 2=SSS, 3=PBCH`)에 대해 다음 순서로 처리:
1. **1/8 CP back-off 샘플 추출:**
   - `sample_off = ssb_time_offset + nb_prefix_samples + symb * (nb_prefix_samples + N_FFT) - floor(nb_prefix_samples / ofdm_offset_divisor)`
   - `rx_sym = rxdata(:, sample_off + (0:N_FFT-1))`
2. **FFT:** `rxF = fft(rx_sym) / sqrt(N_FFT)` (OAI unitary `dft(..., 1)` 정합)
3. **OAI `fftshift_inplace` (표준 `fftshift`와 인덱스 주의!):**
   - `nbins = N_RB_DL * 12`, `half = nbins / 2`
   - 음수 주파수 절반 `rxF(N_FFT - half + 1 : N_FFT)`를 배열 앞(`1 : half`)으로 옮기고, 기존 `1 : (N_FFT - half)`(DC + 양수 주파수 + 0 패딩)를 `half + 1 : N_FFT`로 민다.
   - 결과적으로 유효 `nbins`개 부반송파가 인덱스 `1..nbins`에 연속 배치되며, `ssb_start_subcarrier`는 이 FFT-shifted 배열 기준의 0-based 오프셋이다!
4. **심볼 위상 보상 + 1/8 CP 타임시프트 보상 (`apply_nr_rotation_symbol_fftshifted_RX`):**
   - **심볼 회전 테이블 (`perform_symbol_rotation`, `symb = 0..3`, `slot = 0` 기준):**
     - $T_c = 1 / (480000 \cdot 4096)$, $N_u = 2048 \cdot 64 / 2^\mu$, $N_{\text{cp0}} = 16\cdot 64 + 144\cdot 64 / 2^\mu$, $N_{\text{cp1}} = 144\cdot 64 / 2^\mu$
     - 심볼 `l = 0`은 `Ncp = Ncp0`, `l = 1..3`은 `Ncp = Ncp1`로 누적 시간 `tl` 계산
     - `poff = 2*pi*(tl + Ncp*Tc)*dl_CarrierFreq` -> `rot(l) = exp(-1j * poff)` (단 RX에서는 `rot2 = conj(rot(l)) = exp(+1j * poff)`를 유효 `nbins`개 부반송파에 곱함; `dl_CarrierFreq == 0`이면 1)
   - **1/8 CP 타이밍 시프트 보상 (`init_timeshift_rotation`):**
     - `sample_offset = floor(nb_prefix_samples / ofdm_offset_divisor)`
     - `i = 0..N_FFT-1`에 대해 `poff = -i * 2*pi * sample_offset / N_FFT`, OAI `timeshift_symbol_rotation[i] = cos(poff) + 1j * sin(-poff) = exp(+1j * 2*pi * i * sample_offset / N_FFT)`
     - 이 테이블에도 동일한 `fftshift_inplace(..., nbins, N_FFT)`를 적용한 뒤 유효 `nbins`개 부반송파에 곱함.

### Step 5. SSS 검출 및 잔여 CFO 추정 (`rx_sss_nr`)
1. **추출 (`pss_sss_extract_nr`):**
   - `rxdataF_ssb`의 PSS 심볼(`symb=0`)과 SSS 심볼(`symb=2`)에서 `k_start = ssb_start_subcarrier + 56`부터 `LENGTH_SSS_NR = 127`개 부반송파 추출 (`pss_ext`, `sss_ext`).
2. **PSS 채널 기반 SSS 등화 (`pss_ch_est_nr`):**
   - 각 안테나별로 $\hat{H}^*_{\text{PSS}}(i) = \text{pss\_ext}(i)^* \cdot d_{\text{PSS}}(i)$ 를 구한 뒤, $\text{sss\_comp}(i) = \sum_{a} \text{sss\_ext}(a, i) \cdot \hat{H}^*_{\text{PSS}}(a, i)$ (OAI 고정소수점에서는 `c16mulShift(..., log2_approx(|tmp|^2)/2)`로 정규화).
3. **SSS 시퀀스 생성 (`init_context_sss_nr`, 3GPP TS 38.211 §7.4.2.3):**
   - $x_0(1:7)=[1\;0\;0\;0\;0\;0\;0]$, $x_0(i+7)=\text{mod}(x_0(i+4)+x_0(i), 2)$
   - $x_1(1:7)=[1\;0\;0\;0\;0\;0\;0]$, $x_1(i+7)=\text{mod}(x_1(i+1)+x_1(i), 2)$
   - $N_{ID}^{(1)} \in [0..335]$에 대해 $m_0 = 15\lfloor N_{ID}^{(1)}/112\rfloor + 5 N_{ID}^{(2)}$, $m_1 = N_{ID}^{(1)} \bmod 112$
   - $d_{\text{SSS}}(n) = (1 - 2x_0((n+m_0)\bmod 127))\cdot(1 - 2x_1((n+m_1)\bmod 127))$ (`n = 0..126`)
4. **위상 가설 탐색 + $N_{ID}^{(1)}$ 결정:**
   - `base_power = sqrt(sum(|sss_comp|^2))`
   - `phase_to_try = [0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12, 14, -14]`
   - 각 위상 인덱스별 회전 `angle = (pi / 3 / 15) * phase_to_try(idx)`, `rot = exp(1j * angle)` 적용 후, 모든 후보 $N_{ID}^{(1)}$에 대해:
     $$\text{metric} = \sum_{i=1}^{127} d_{\text{SSS}}(i) \cdot \left(\Re(\text{rot})\Re(\text{sss\_comp}(i)) - \Im(\text{rot})\Im(\text{sss\_comp}(i))\right)$$
     *(OAI C 코드의 `rot.r * sss_comp.r - rot.i * sss_comp.i` = $\Re(\text{rot}\cdot \text{sss\_comp})$와 정확히 일치)*
   - 최대 `metric / base_power >= SSS_METRIC_FLOOR_NR` (`= 3`)이면 위상 루프 조기 종료(`break`).
   - 최종 `max_metric / base_power < 3`이면 실패 처리하고 다음 `nid2` 후보로 이동. 성공 시 `nid_cell = nid2 + 3 * nid1`.
5. **SSS 잔여 FFO 추정 (`ffo_sss`):**
   - $\text{sig\_sum} = \sum_{i=1}^{127} d_{\text{SSS}}(N_{ID}^{(1)}, i) \cdot \text{sss\_comp}(i)$
   - `freq_offset_sss = scs * atan2(imag(sig_sum), real(sig_sum)) / (4.3 * pi)`
   - **주의:** OAI `nr_search_ssb_common()`는 `freq_offset_sss`를 반환만 할 뿐 `nr_pbch_detection()` 전에 시간/주파수 버퍼를 다시 보상하지 않는다(이후 `ssbInfo->freqOffset`에만 합산). 동일 동작(Baseline)과 재보상 개선 옵션(Toggle)을 구분 구현할 것.

### Step 6. PBCH DM-RS 가설 탐색 및 정렬 (`nr_pbch_detection` 앞단 + `nr_pbch_dmrs_correlation`)
- 후보 개수: `N_L = (Lmax == 4) ? 4 : 8`, `N_hf = (Lmax == 4) ? 2 : 1` -> 총 `N_L * N_hf`개 `(hf, l)` 가설 (`0`-based: `hf = 0..N_hf-1`, `l = 0..N_L-1`).
- **Gold 시퀀스 (`nr_gold_pbch`):**
  - `i_ssb = mod(l, Lmax)`, `i_ssb2 = i_ssb + 4 * hf`
  - $c_{\text{init}} = 2^{11}(i_{\text{ssb2}}+1)(\lfloor N_{ID}/4\rfloor + 1) + 2^6(i_{\text{ssb2}}+1) + (N_{ID} \bmod 4)$
  - 3GPP TS 38.211 §5.2.1 Gold 시퀀스 $N_c = 1600$ 이후 288비트 $c(0..287)$ 생성 -> 144개 QPSK 공액 파일럿:
    $$\text{pilot}(p) = \frac{(1 - 2c(2p)) - j(1 - 2c(2p+1))}{\sqrt{2}},\quad p = 0..143$$
    *(주의: OAI `nr_pbch_dmrs_rx(..., true)`는 이미 공액 `conj(tx_dmrs)`를 반환하며 `pilot(0..59)`=symbol 1(60개), `pilot(60..83)`=symbol 2(24개), `pilot(84..143)`=symbol 3(60개)로 분할됨)*
- **DM-RS 상관 메트릭 (`nr_pbch_dmrs_correlation`):**
  - `k_shift = mod(nid_cell, 4)`
  - PBCH 심볼 `dmrss = 0, 1, 2` (즉 `rxdataF_ssb`의 `symb = 1, 2, 3`)에 대해, 각 안테나의 부반송파 `ssb_start_subcarrier + k_shift + 4*m` (`m = 0..59`, 단 `dmrss == 1`에서는 `m = 12..47` 36개 파일럿=144 RE SSS 구간을 건너뛰어 `m = 0..11, 48..59`만 사용)에서 `rxF * pilot` 복소 내적 합산:
    - OAI `c32x16maddShift(*pil, rxF[re], ..., 15)`는 일반 복소곱 `(pil.r*rx.r - pil.i*rx.i) + j*(pil.r*rx.i + pil.i*rx.r)`이므로 이미 공액인 `pilot`과 `rxF`의 곱, 즉 $\sum_p \text{rxF}_p \cdot \text{dmrs\_tx}_p^*$ 와 같다.
  - 3개 PBCH 심볼의 복소 상관을 합산한 `cumul`에 대해 `metric = abs(cumul)^2`.
- 모든 `(hf, l)` 가설을 `metric` 내림차순 정렬(`best_ssb`)하여 반환한다.
- **이 시점까지가 채널 추정 직전 단계**이며, 이후 `best_ssb` 상위 가설부터 `(i_ssb, n_hf, nid_cell, rxdataF_ssb(2:4,:,:))`를 채널 추정기(`nr_pbch_channel_estimation` / `YeDNN`)에 입력하면 된다.

---

## 3. 구현 가이드라인 및 검증 체크리스트
1. **이중 정밀도 모드 분리:** 먼저 `complex double` 기준으로 수학적 정합성을 구현하고, 필요 시 OAI `int16` 고정소수점(`Q15` / `>> 15` shift, `SCALING_PSS_NR=12`) 모드를 옵션으로 두어 양자화 오차를 분리 검증하라.
2. **MATLAB 함정 방지:**
   - OAI의 `fftshift_inplace`는 전체 `N_FFT`의 절반을 돌리는 MATLAB `fftshift()`가 아니라 **`N_RB_DL * 12` 대역폭의 절반(`nbins/2`)만 왼쪽으로 이동**시킨다.
   - `1/8 CP` back-off와 `init_timeshift_rotation` 방향(`+j`), `perform_symbol_rotation`의 RX 공액(`rot2.i = -rot2.i`) 부호가 서로 정확히 상쇄되도록 검증하라.
   - SSS 검출에서 `metric`은 복소 제곱이 아니라 **`rot * sss_comp`의 실수부 합**이다.
3. **교차 검증 테스트 스크립트 작성:**
   - 3GPP 5G Toolbox 또는 간단한 MATLAB OFDM SSB 송신기(알려진 `PCI`, `i_ssb`, `n_hf`, 지연 `tau`, CFO `df`, AWGN)를 붙인 `test_oai_ssb_pre_ce.m`을 작성하라.
   - 추가 검증으로 OAI `nr_pbchsim`이나 실신호 `.dat` IQ 파일을 불러와 OAI C 로그의 `(nid2, sync_pos, freq_offset_pss, nid_cell, freq_offset_sss, best_ssb(1))`와 **동일하게 일치하는지** 비교하라.
```
