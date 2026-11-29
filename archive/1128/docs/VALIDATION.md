# 실험 설정과 검증 안내

## 시뮬레이션 가정

실험은 JSON capture 설정에서 읽은 사업자별 SSB 파라미터를 사용합니다. 한 trial에서 생성한 waveform, 채널 입력, 실용적인 수신기 동기화 결과를 모든 estimator가 공유합니다. `nrssb.search`가 실패한 trial도 모든 estimator의 `Trials` 분모에 포함합니다. CRC PASS는 BCH decoder가 반환한 CRC 값이 0인 경우로 집계하며, 전송 MIB와 수신 MIB의 일치 여부를 기준으로 바꾸지 않습니다.

생성된 대상은 정상 CP, 30 kHz SCS, 30.72 MHz sample rate, Nfft 1024, Case C 설정을 사용한 isolated SSB입니다. 이 결과로부터 40 ms 전체 carrier나 연속적인 burst 검증을 주장하지 않습니다.

FR1의 30 kHz common SCS profile에서 `Kssb`는 15 kHz common subcarrier 단위로 계산합니다. capture metadata에서 얻은 값은 LG U+ 12, SKT 12, KT 16이며, generator는 이 값을 BCH `idxoffset`으로 사용합니다. 이 값은 receiver가 blind search로 결정하는 SSB index와 별개입니다. 각 trial은 seed 기반의 무작위 24-bit binary payload를 BCH에 입력합니다. payload는 encode/decode CRC 경로를 검증하는 synthetic payload이며, ASN.1 규칙에 맞춰 의미 있는 MIB field를 구성한 메시지는 아닙니다.

실험 runner는 transmitted waveform에 carrier frequency offset을 주입하지 않으므로 SNR curve의 transmitter CFO는 0 Hz입니다. 별도의 `test_core/testBlindSearchTimingAndCFO` unit test는 SKT waveform에 -3911 Hz CFO와 37-sample delay를 주입해 blind synchronization을 확인합니다. 이 unit test는 receiver CFO 처리 경로를 검증하며, SNR curve에서 CFO 분포를 비교하지 않습니다.

SNR은 unit-energy SSB 심볼에 대한 송신 기준 per-subcarrier Es/N0입니다. MATLAB 5G noise reference의 SISO 정규화를 따르면 선형 SNR을 `gamma = 10^(SNRdB/10)`으로 둘 때 time-domain complex noise의 total variance는 `1/(Nfft*gamma)`이며, OFDM demodulation 후 알려진 frequency-domain variance는 `1/gamma`입니다. TDL-B와 CDL-B는 정규화된 channel gain을 사용하며, 매 realization의 측정 수신 전력으로 잡음 크기를 보정하지 않습니다. 이 분석적으로 알려진 주파수 영역 분산은 estimator 및 PBCH soft decoder에 전달됩니다.

LMMSE는 각 trial의 실제 path gain을 사용하지 않습니다. 설정한 `DelaySpread`를 RMS 지연으로 가정한 unit-power exponential PDP의 주파수 상관은 `R_f(Δf) = exp(j 2π τ_rms Δf)/(1 + j 2π τ_rms Δf)`로 둡니다. 위상 항은 PDP의 평균 지연을 0으로 재중심화합니다. 시간 상관은 `MaximumDopplerShift`를 사용한 `J0(2π f_D Δt)`로 두며, 심볼 간격은 `1/SCS`로 근사합니다. 이 covariance는 채널 실현값이 아니라 estimator의 모델 가정입니다.

LMMSE는 phase alignment를 DM-RS만으로 계산합니다. 인접 DM-RS LS 값에서 주파수 phase slope를 구해 FFT timing offset을 추정하고, 이 offset을 한 normal-CP 구간으로 제한합니다. 각 PBCH DM-RS symbol의 공통 phase도 동일한 subcarrier에 놓인 pilot을 비교해 구하고, symbol 방향으로 phase를 unwrap한 뒤 선형 보간 또는 외삽합니다. 두 위상 성분을 제거한 pilot로 2-D covariance 예측을 수행한 다음, 예측값에 주파수 phase slope와 symbol별 공통 phase를 다시 적용합니다. 이 처리는 observed DM-RS로 phase 변화를 정렬하는 estimator 가정이며, 실제 channel path, 송신 grid, decoder 결과를 사용하지 않습니다. 일반적인 carrier frequency offset 추정기를 대신하지도 않습니다. CFO가 있는 입력의 coarse synchronization은 별도 receiver 경로에서 처리해야 합니다. 현재 normal-CP profile에서 LMMSE의 timing 제한은 72 samples입니다.

LMMSE의 2-D covariance는 unpiloted RE를 직접 예측하므로 중앙 gap, edge RE, 첫 SSB symbol을 선형 보간으로 처리하지 않습니다. `testLMMSEHandlesPositiveAndNegativeTimingShiftedPilots`는 ±48-sample timing offset과 symbol당 1.9 rad phase progression이 있는 DM-RS-only synthetic channel에서 추정 channel의 RMSE 0.02 미만, timing 추정 오차 3 samples 미만을 확인합니다. 이 검증은 해당 구성에서의 estimator 동작을 확인하며, 다른 채널 모델과 모든 CFO 조건에 대한 성능을 보장하지 않습니다.

`LS + interpolation`은 각 DM-RS symbol 안에서 central gap을 linear interpolation으로 연결하고, frequency edge에서는 가장 가까운 pilot 값을 유지합니다. 시간 edge는 가까운 두 DM-RS symbol에서 linear extrapolation합니다. `LS + FIR`도 중앙 gap을 linear interpolation으로 채우지만, FIR smoothing support는 median pilot spacing의 1.5배보다 큰 pilot gap에서 분리합니다. 따라서 FIR은 중앙 gap을 가로질러 pilot 값을 섞지 않습니다. 이 estimator도 frequency edge에서 가까운 pilot 값을 유지하고, 시간 edge에서는 linear extrapolation합니다.

DFT/IDFT estimator는 `DFTDelaySpreadMultiplier * DelaySpread`에 수신기 timing margin을 더해 허용 지연 support를 정합니다. 240개 SSB subcarrier의 IDFT bin 간격은 `1/(240*SCS)`입니다. 구현은 물리 delay support와 one ordinary CP timing margin을 포함하는 앞쪽 nonnegative bin과 timing margin에 해당하는 끝쪽 negative bin을 보존하고 나머지 bin을 0으로 둡니다. timing margin은 normal-CP `nrOFDMInfo`의 세 번째 symbol CP 길이로 계산하며, 현재 설정에서는 72 samples입니다. `DelaySpread=100 ns`, `DFTDelaySpreadMultiplier=5`, `SCS=30 kHz`, `SampleRate=30.72 MHz`일 때 17개의 negative delay bin과 22개의 nonnegative delay bin을 유지합니다. Delay-domain 처리를 시작하기 전에 central DM-RS gap을 linear interpolation으로 채우고, frequency edge에서는 가까운 pilot 값을 유지합니다. 네 symbol 전체의 시간 방향 channel estimate는 DM-RS symbols에서 linear extrapolation합니다.

## 실행과 결과 파일

`run_ssb_simulation("quick")`은 `[-10 0 10]` dB SNR grid에서 각 지점마다 2회 실행합니다. 이 모드는 waveform 생성부터 AWGN, TDL-B, CDL-B 처리와 plotting까지 경로가 연결되는지 확인하는 smoke curve입니다. trial 수가 작으므로 성능 비교나 안정된 통계 추정에 사용하지 않습니다. quick 결과에서 trial 하나의 CRC 결과가 바뀌면 성공률이 50 percentage points 변합니다.

`run_ssb_simulation("full")`은 기본 SNR `-15:5:15` dB와 SNR별 100 trials를 사용합니다. 이는 quick보다 작은 간격의 곡선을 만들지만 confidence interval 없이 100 trials만으로 모든 환경에서 충분한 통계적 확실성을 보장하지는 않습니다. 보고용 비교에는 더 많은 trials와 반복 seed를 사용하고 변동 구간도 계산해야 합니다.

`results/matlab_ssb`에 저장되는 파일은 다음과 같습니다.

- MAT에는 `results` struct, 전체 config, profile, counts, success rate, per-trial waveform/channel seed와 artifact path가 저장됩니다.
- CSV에는 `Channel`, `Estimator`, `SNRdB`, `Trials`, `PassCount`, `SuccessRatePercent`와 `Seed`, `Operator`, `ConfigurationJSON`이 저장됩니다.
- 기본 CRC 요약 PNG에는 각 채널의 별도 panel, estimator legend, CRC PASS success rate, SNR, Operator, seed, trials/SNR가 표시됩니다.
- 기본 진단 PNG와 FIG는 채널마다 생성됩니다. 파일명에 `_diagnostics_<channel>` 접미사가 포함되며, MAT의 `results.ArtifactPaths.DiagnosticsPNG`와 `results.ArtifactPaths.DiagnosticsFIG`에 각 경로가 저장됩니다.

`MakeDiagnosticPlots=true`인 경우 runner는 채널별로 가장 높은 설정 SNR에서 첫 번째 trial의 observation과 estimator별 decode 결과를 보존합니다. 사례 선택은 CRC 결과와 무관하며, 실험 중 이미 계산한 데이터를 사용하므로 채널과 RNG를 다시 실행하지 않습니다. PSS의 NID2, 검출된 NID2에 조건화한 SSS의 NID1, PBCH DM-RS의 `i_bar_SSB`별 normalized correlation에서 각각 수치상 최댓값을 `x`로 표시합니다. receiver가 기존 roughness 기준으로 선택한 SSB index와 DM-RS correlation 최댓값이 다르면 두 값을 구분해 표시합니다. 수신 PBCH constellation은 동기화와 CFO 보정이 끝난 SSB grid의 실제 RE를 사용하고, equalized constellation은 estimator별 실제 equalizer 출력을 사용합니다.

기본 `FigureVisible` 값은 `"on"`이므로 대화형 MATLAB 세션에서 Figure가 보입니다. 자동화 또는 headless 실행에서는 `config.FigureVisible = "off"`로 설정합니다. `MakeDiagnosticPlots=false`는 채널별 진단 Figure만 끄고 CRC 요약 Figure는 유지합니다. `MakePlots=false`는 모든 Figure 생성을 끕니다. 두 설정을 끄더라도 저장된 `results.Diagnostics.Examples`의 생성 여부는 `MakeDiagnosticPlots` 값에 따릅니다.

파일명에 Operator, SNR 범위, SNR 개수, trials/SNR, seed, 생성 시각이 포함됩니다. 같은 파일이 이미 존재하면 번호를 추가해 기존 결과를 덮어쓰지 않습니다.

## MATLAB 테스트

저장소 루트에서 다음 명령으로 실험 모듈 테스트를 실행할 수 있습니다.

```matlab
addpath(fullfile(pwd, "matlab"));
results = runtests(fullfile(pwd, "tests", "matlab", "test_experiment.m"));
table(results)
```

테스트는 search 실패 시 분모 처리, CRC 값에 따른 pass count, trial seed의 독립성과 재현성, 설정 검증, 채널별 panel과 estimator legend, 선과 marker의 구분, caller RNG 상태 보존을 확인합니다. Estimation suite는 DM-RS-only 입력 사용, timing-shifted 채널 추정, 여러 seed와 SNR의 AWGN CRC 복구, 세 채널의 noise calibration을 확인합니다. 40 dB AWGN 조건에서 세 profile과 네 estimator의 CRC PASS도 확인합니다.

## 실행 증거

2026-11-12에 MATLAB `26.1.0.3346908 (R2026a) Update 5`에서 전체 suite를 실행했습니다.

```text
matlab -batch "addpath(fullfile(pwd,'matlab')); testResults=runtests(fullfile(pwd,'tests','matlab')); disp(table(testResults)); assert(all([testResults.Passed]) && ~any([testResults.Incomplete]));"
```

전체 suite는 37 passed, 0 failed, 0 incomplete였습니다. 당시 구성은 `test_core.m` 5/5, `test_core_diagnostics.m` 7/7, `test_diagnostic_plots.m` 7/7, `test_estimation.m` 9/9, `test_experiment.m` 9/9였습니다. 이후 Figure layout만 수정한 plotting worker가 `test_diagnostic_plots.m`을 다시 실행해 8 passed, 0 failed, 0 incomplete를 확인했습니다. integration 파일의 Code Analyzer 결과는 0 issue였습니다.

Headless quick 실행은 기존 MAT snapshot에서 진단 Figure만 다시 그려 저장했습니다. 따라서 수정 후 그림은 같은 observation과 decode 데이터를 사용하며, 채널이나 RNG를 다시 실행하지 않았습니다. 이 quick 결과는 AWGN, TDL-B, CDL-B의 각 SNR에서 2회씩 총 18회 실행한 이전 integration 결과입니다.

```text
matlab -batch "addpath(fullfile(pwd,'matlab')); loaded=load('results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663.mat','results'); savedResults=loaded.results; diagnosticFigures=nrssb.plot_diagnostics(savedResults); for k=1:numel(diagnosticFigures), exportgraphics(diagnosticFigures(k),savedResults.ArtifactPaths.DiagnosticsPNG(k),'Resolution',180,'BackgroundColor','white'); savefig(diagnosticFigures(k),savedResults.ArtifactPaths.DiagnosticsFIG(k)); end"
```

아홉 channel/SNR 조합에서 search는 각각 2/2 성공했습니다. 각 성공률은 네 estimator 모두에 동일하게 적용됩니다.

| Channel | -10 dB | 0 dB | 10 dB |
| --- | ---: | ---: | ---: |
| AWGN | 0/2 | 0/2 | 2/2 |
| TDL-B | 0/2 | 0/2 | 2/2 |
| CDL-B | 0/2 | 2/2 | 2/2 |

따라서 네 estimator 각각의 quick CRC PASS 합계는 18회 중 8회입니다. 이 결과는 SNR별 2회만 사용한 smoke curve이므로 estimator benchmark나 안정된 통계 추정으로 해석하지 않습니다.

기존 trial data와 MAT 경로를 보존한 채 진단 PNG와 FIG를 덮어써 갱신했습니다. MAT에서 다시 불러온 세 대표 사례는 모두 가장 높은 SNR인 10 dB의 첫 번째 trial이었습니다. MATLAB에서 각 FIG 파일을 열어 8개 axes와 모든 correlation, received PBCH, estimator별 equalized PBCH 점이 MAT snapshot과 일치하는지 확인했습니다. 세 PNG도 각각 직접 열어 correlation maximum `x` marker와 제목의 겹침 여부를 확인했으며, 세 채널 모두 제목이 겹치지 않았습니다.

- MAT: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663.mat`
- CSV: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663.csv`
- CRC summary PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663.png`
- AWGN diagnostic PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663_diagnostics_AWGN.png`
- AWGN diagnostic FIG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663_diagnostics_AWGN.fig`
- TDL-B diagnostic PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663_diagnostics_TDL-B.png`
- TDL-B diagnostic FIG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663_diagnostics_TDL-B.fig`
- CDL-B diagnostic PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663_diagnostics_CDL-B.png`
- CDL-B diagnostic FIG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663_diagnostics_CDL-B.fig`

MAT profile에는 `Kssb=12`, SNR grid `[-10 0 10]`, seed `20261112`, trials/SNR 2가 기록되어 있습니다. CSV에는 36개 summary row와 9개 column이 있으며 모든 `Trials` 값은 2입니다. CSV의 `Seed`와 `ConfigurationJSON`은 모든 row에서 같은 값입니다. PNG 크기는 AWGN 2773 x 1667, TDL-B 2767 x 1667, CDL-B 2767 x 1667 pixels입니다. Quick 결과는 SNR별 2회만 사용하므로 benchmark나 안정된 통계 추정으로 해석하지 않습니다.

MATLAB Code Analyzer는 integration worker가 수정한 다섯 MATLAB 파일에서 0 issue를 보고했습니다. Capture 검증과 full benchmark는 이번 변경에서 다시 실행하지 않았습니다.

아래 real capture 검증 결과는 이전 검증에서 확인한 기록입니다. 이번 수정은 LMMSE estimation과 실험 plot/test 범위에 있으므로 이 검증을 다시 실행하지 않았고, 기존 결과를 새 synthetic test 결과와 구분하여 보존합니다.

기존 capture 검증 스크립트는 이전 검증에서 다음 명령으로 실행했습니다.

```text
matlab -batch "captureResults=verify_all_initial_search(); assert(captureResults.lgu.CRC==0 && captureResults.skt.CRC==0 && captureResults.kt.CRC==0,'One or more captures failed CRC.');"
```

LG U+는 PCI 960과 SSB index 4, SKT는 PCI 508과 SSB index 1, KT는 PCI 325와 SSB index 1에서 모두 CRC 0을 반환했습니다. 이 capture 검증은 보존된 `verify_*` 스크립트의 기존 결과이며, 이번 20개 MATLAB test나 새 isolated SSB quick 결과와 혼합하지 않았습니다. 새 isolated SSB runner의 benchmark 결과로도 해석하지 않습니다. Full run은 실행하지 않았습니다.

핵심 metadata와 동기화 구현을 업데이트한 뒤 `test_core.m`도 별도로 실행했습니다. 5 passed, 0 failed, 0 incomplete였으며, capture별 `Kssb=[12 12 16]`, BCH index offset, 세 profile의 noiseless estimator round-trip, 그리고 -3911 Hz CFO 및 37-sample delay를 사용하는 blind synchronization test를 확인했습니다.

## PSS time-domain sample axis 변경 검증

2026-11-12 MATLAB R2026a에서 PSS panel을 PSS identity score-versus-NID2에서 실제 matched-correlation-versus-time-sample trace로 변경했습니다. 좌표는 `PSSTimeCorrelation.SampleOffsets`에 저장된 0-based 수신 input waveform sample이며, 각 좌표가 PSS OFDM symbol CP의 첫 sample을 가리킵니다. 따라서 sample offset에는 channel output 안에 있는 지연이 포함됩니다. PSS reference는 `nrPSS`와 `nrOFDMModulate`로 만들고 CP를 포함합니다. 현재 30 kHz, Nfft=1024 profile의 short normal CP 길이는 72 samples이므로 reference 길이는 1,096 samples입니다. Sliding window는 reference 길이만큼의 연속 입력 sample을 사용하므로 correlation이나 matched-filter delay를 좌표에 더하지 않습니다. 각 값은 `sqrt(reference energy * sliding received-window energy)`로 정규화합니다. SSB band translation에는 profile의 SSB center와 carrier center를 사용하고, CFO 보정에는 receiver가 추정한 CFO만 사용합니다. 송신 timing과 PCI는 trace helper에 전달하지 않습니다.

`nrssb.search`는 큰 trace를 계산하지 않고 빈/unavailable field만 둡니다. Runner가 이미 선택한 각 channel의 최대 설정 SNR 첫 trial에 한해 수신 waveform에서 trace를 만든 뒤 저장 snapshot에 붙입니다. 이 보조 계산은 기존 synchronization, decoding, channel, trial seed와 RNG 흐름을 바꾸지 않습니다. NID2 열은 `0:2` 순서이며, 각 곡선은 `SampleOffsets`의 실제 모든 offset에서 계산합니다. `Correlations.PSS`의 3 identity scores는 호환성을 위해 남기지만 plot은 사용하지 않습니다. 기존 snapshot에 trace가 없으면 PSS panel은 unavailable로 표시합니다. 과거 MAT에는 raw received waveform이 없으므로 기존 MAT를 다시 그리는 작업으로 새로운 time correlation을 복원할 수 없습니다.

테스트 전체는 **42 passed, 0 failed, 0 incomplete**였습니다. 다음 명령은 `test_core.m` 5개, `test_core_diagnostics.m` 10개, `test_diagnostic_plots.m` 9개, `test_estimation.m` 9개, `test_experiment.m` 9개를 포함해 전체 suite를 실행했습니다.

```text
matlab -batch "addpath(fullfile(pwd,'matlab')); testResults=runtests(fullfile(pwd,'tests','matlab')); fprintf('SUITE_TOTAL=%d PASSED=%d FAILED=%d INCOMPLETE=%d\\n',numel(testResults),nnz([testResults.Passed]),nnz([testResults.Failed]),nnz([testResults.Incomplete])); assert(all([testResults.Passed]) && ~any([testResults.Incomplete]));"
```

추가 회귀 검사는 deterministic noiseless waveform에 낮은 유한 잡음을 넣어 가장 큰 matched correlation이 PSS CP 시작 sample을 찾는지 확인했습니다. 그 입력 앞에 37개 sample을 삽입하면 trace의 global peak도 정확히 37 sample 이동했습니다. -3911 Hz의 CFO를 합성 입력에 적용하고 같은 receiver CFO estimate를 주면 global peak가 올바른 CP 시작 sample과 NID2로 돌아옵니다. PCI와 SSB index field를 제거한 profile에서도 trace 값이 같아 helper가 송신 PCI나 SSB index를 사용하지 않음을 확인했습니다. Plot test는 세 curve의 `XData`가 저장된 `SampleOffsets`와 일치하고 `x` marker의 좌표와 값이 전체 matrix의 global maximum과 같음을 확인했습니다. zero-energy input은 유한한 0 trace를 내며, short/empty input, CFO가 없는 실패 입력, 과거 trace field가 없는 snapshot은 unavailable로 처리합니다. SSS의 NID1 축, PBCH DM-RS의 `i_bar_SSB` 축, 모든 기존 수신/equalized PBCH symbol 값도 plot test에서 확인했습니다.

R2026a에서 관련 Toolbox API help를 확인했습니다. `nrOFDMModulate`는 resource grid와 SCS, initial slot 인수를 받고, `Nfft`, `SampleRate`, normal `CyclicPrefix`, `Windowing` 설정을 지원합니다. `nrPSSIndices`, `nrPSS`, `nrOFDMInfo` help도 확인했으며 `version('-release')` 결과는 `2026a`였습니다. Code Analyzer는 수정한 7개 MATLAB source/test 파일에서 0 issue를 반환했습니다.

Headless evidence quick run은 seed `20261112`, channel AWGN/TDL-B/CDL-B, SNR `[-10 0 10]` dB, SNR당 2 trial로 **18 trials**를 새로 실행했습니다. 모든 channel/SNR 조합의 search가 2/2 성공했습니다. 각 estimator에서 AWGN은 `[0/2, 0/2, 2/2]`, TDL-B는 `[0/2, 0/2, 2/2]`, CDL-B는 `[0/2, 2/2, 2/2]` CRC PASS였으며, 각 estimator의 합계는 18회 중 8회입니다. 이 smoke 결과는 benchmark나 안정된 통계 추정으로 해석하지 않습니다.

실행 명령은 다음과 같습니다.

```text
matlab -batch "addpath(fullfile(pwd,'matlab')); config=nrssb.default_config(); config.SNRdB=[-10 0 10]; config.TrialsPerSNR=2; config.FigureVisible='off'; config.SaveResults=true; config.MakePlots=true; config.MakeDiagnosticPlots=true; results=run_ssb_simulation(config); disp(results.ArtifactPaths); disp(results.Summary);"
```

신규 MAT snapshot의 모든 대표 사례는 SNR 10 dB, trial 1이며 각각 trace가 available입니다. AWGN의 global PSS maximum은 sample 4432, NID2=0, value 0.735955158이고, TDL-B는 sample 4446, NID2=0, value 0.440006612이며, CDL-B는 sample 4439, NID2=0, value 0.585251122입니다. AWGN trace에는 18,713개 offset이 있고 fading trace에는 channel output tail을 포함해 18,743개 offset이 저장되었습니다.

진단 PNG와 FIG는 방금 생성한 새 MAT snapshot의 trace와 decode snapshot에서 export했습니다. 각각의 FIG를 `openfig(...,'new','invisible')`로 다시 열어 PSS line 3개의 `XData`가 저장 offset과 같은지, global maximum marker가 저장 matrix의 최대값과 같은지 확인했습니다. 세 PNG도 각각 직접 열어 PSS sample 축, 최대 marker와 label, SSS/DM-RS panel, constellation panel을 확인했습니다. PSS sample 축은 중복 없는 `0, 5000, 10000, 15000` tick을 표시합니다.

- MAT: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237.mat`
- CSV: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237.csv`
- CRC summary PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237.png`
- AWGN diagnostic PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237_diagnostics_AWGN.png`
- AWGN diagnostic FIG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237_diagnostics_AWGN.fig`
- TDL-B diagnostic PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237_diagnostics_TDL-B.png`
- TDL-B diagnostic FIG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237_diagnostics_TDL-B.fig`
- CDL-B diagnostic PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237_diagnostics_CDL-B.png`
- CDL-B diagnostic FIG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_174846_237_diagnostics_CDL-B.fig`

이 결과에서 저장한 CSV는 36 summary rows를 포함하고 각 `Trials` 값은 2입니다. 이전 MAT snapshot `nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_163125_663.mat`은 본 변경 전 데이터입니다. 해당 MAT의 Observation field를 열어 확인한 결과, `PSSTimeCorrelation`도 raw waveform field도 없었습니다. 이 새 검증에서는 trace를 포함한 신규 MAT를 생성하고 사용했으며, 이전 snapshot을 current time-axis evidence로 취급하지 않았습니다. channel estimator, CRC decision, RNG seed는 변경하지 않았습니다.
