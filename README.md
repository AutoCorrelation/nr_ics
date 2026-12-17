# NR ICS

이 저장소는 NRdump에 저장된 LG U+, SKT, KT capture 설정을 사용하여 isolated 5G NR SSB의 초기 동기화와 PBCH CRC PASS 성공률을 재현하는 MATLAB 실험 환경입니다. 기존 capture와 `verify_*` 스크립트는 그대로 보존합니다. 이전 MATLAB/Python/Sionna 파이프라인과 벤치마크는 [archive 안내](archive/2026-11-12_ssb_sionna/ARCHIVE.md)에서 확인할 수 있습니다.

## 실행

MATLAB R2026a와 5G Toolbox가 설치된 환경에서 저장소 루트로 이동한 뒤 다음 명령을 실행합니다.

```matlab
results = run_ssb_simulation("quick");
```

`quick`은 SNR `[-10 0 10]` dB에서 각 SNR마다 2회 실행하는 smoke curve입니다. 통계적으로 안정된 benchmark로 해석하지 않습니다. 기본 설정으로 전체 실험을 실행하려면 다음 명령을 사용합니다.

```matlab
results = run_ssb_simulation("full");
```

기본 설정은 각 SNR에서 100회 실행합니다. `nrssb.default_config()` 결과를 수정해 사용자 설정을 전달할 수도 있습니다.

```matlab
config = nrssb.default_config();
config.Operator = "skt";
config.SNRdB = [-5 0 5];
config.TrialsPerSNR = 20;
results = run_ssb_simulation(config);
```

실행 결과는 기본적으로 `results/matlab_ssb`에 MAT, CSV, CRC 요약 PNG, 채널별 진단 PNG와 MATLAB FIG 파일로 저장합니다. `results.Summary`에는 Channel, Estimator, SNRdB, Trials, PassCount, SuccessRatePercent가 들어갑니다. CSV에는 재현을 위한 Seed와 전체 ConfigurationJSON도 기록합니다. 모든 동기화 시도는 CRC PASS 여부와 관계없이 Trials 분모에 포함됩니다.

기본값인 `MakeDiagnosticPlots=true`는 채널마다 설정된 SNR 중 가장 높은 지점의 첫 번째 trial을 대표 사례로 저장합니다. 사례 선택에는 CRC 결과를 사용하지 않으며, 이미 수행한 동기화와 복호화 데이터를 그대로 사용합니다. 진단 Figure의 PSS panel은 수신 waveform에서 측정한 시간 영역 matched correlation을 sample offset에 따라 표시합니다. NID2=0, 1, 2를 각각 곡선으로 그리고, 전체 수치 최댓값의 `x`와 sample, NID2, correlation 값을 표시합니다. sample offset은 입력 waveform의 0-based 좌표이며, PSS OFDM symbol의 CP 첫 sample을 가리킵니다. SSS는 검출된 NID2에 조건화한 NID1 축을 유지하고, PBCH DM-RS는 `i_bar_SSB` 축을 유지합니다. 두 panel도 각각 수치 최댓값을 표시합니다. 이 밖에 수신 PBCH constellation과 estimator별 equalized PBCH constellation을 포함합니다. 대표 데이터는 `results.Diagnostics.Examples`에서 확인할 수 있고, 시간 영역 PSS trace는 대표 trial에만 보관합니다. 예전 MAT snapshot에는 raw received waveform이 없으므로 그 snapshot에 시간 영역 trace를 새로 만들 수 없습니다. trace가 저장되지 않은 snapshot은 PSS panel을 unavailable로 표시하며 기존 세 identity score를 sample 축에 대신 그리지 않습니다. 진단 PNG와 FIG 경로는 `results.ArtifactPaths.DiagnosticsPNG` 및 `results.ArtifactPaths.DiagnosticsFIG`에 저장됩니다. `MakeDiagnosticPlots=false`를 지정하면 CRC 요약 Figure는 유지하면서 채널별 진단 Figure만 끌 수 있습니다. `MakePlots=false`를 지정하면 모든 Figure 생성을 끕니다.

MATLAB 테스트나 headless 실행에서는 Figure 창을 표시하지 않도록 설정할 수 있습니다.

```matlab
config = nrssb.default_config();
config.FigureVisible = "off";
results = run_ssb_simulation(config);
```

## 수신 IQ Threshold 실험

저장된 NRdump IQ에 이진 Threshold hard decision을 적용하고 PBCH CRC를 비교하는 별도 실험은 [실험 README](experiments/threshold_quantized_iq/README.md)에서 시작합니다. 해당 디렉터리의 [AGENTS.md](experiments/threshold_quantized_iq/AGENTS.md)는 실험 규칙과 실행 harness를 설명하고, 자세한 Threshold 정의와 결과 한계는 실험 설계서에 기록했습니다.

## 범위와 가정

시뮬레이터는 40 ms 전체 carrier를 생성하지 않고, Case C 배치와 BCH 인코딩 PBCH를 포함한 isolated SSB 하나를 처리합니다. 각 trial은 seed로 재현할 수 있는 무작위 24-bit payload를 BCH에 입력합니다. 이 payload는 BCH encode/decode 경로를 검증하며, 의미 있는 ASN.1 MIB field를 구성한 메시지는 아닙니다. 실험 runner는 waveform에 carrier frequency offset을 추가하지 않으므로 SNR curve는 0 Hz 송신 CFO 조건을 가정합니다. `test_core/testBlindSearchTimingAndCFO`는 별도로 -3911 Hz offset을 주입해 receiver CFO search를 확인합니다.

SNR은 unit-energy SSB 심볼을 기준으로 한 transmit-reference per-subcarrier Es/N0입니다. 수신기는 각 channel realization의 측정 수신 전력으로 잡음 전력을 다시 맞추지 않습니다. TDL-B와 CDL-B도 설정된 정규화 channel gain을 적용한 뒤 동일한 분석적 잡음 분산을 사용합니다.

LMMSE는 PBCH DM-RS만 사용하여 주파수 방향 phase slope와 DM-RS symbol별 공통 phase를 추정합니다. 추정한 phase를 제거한 뒤 중앙이 0 mean delay인 exponential-PDP covariance로 channel을 예측하고, 예측 결과에 phase를 다시 적용합니다. 주파수 phase slope가 나타내는 equivalent timing offset은 normal CP 한 구간으로 제한합니다. 이 phase alignment는 관측한 DM-RS에 기반한 수신기 가정이며, 송신 grid나 실제 channel path를 참조하지 않습니다. 자세한 covariance 식과 한계는 [검증 안내](docs/VALIDATION.md)를 참고합니다.

MATLAB 테스트는 다음과 같이 실행합니다.

```matlab
addpath(fullfile(pwd, "matlab"));
results = runtests(fullfile(pwd, "tests", "matlab"));
table(results)
```

테스트의 실행 기록과 모델링 가정은 [검증 안내](docs/VALIDATION.md)에 설명되어 있습니다.

## 진단 Figure 검증

초기 진단 Figure 통합은 MATLAB R2026a Update 5에서 37/37 통과했습니다. 당시 재사용한 MAT snapshot은 PSS-vs-NID2 panel보다 앞서 생성되었으며 시간 영역 trace가 없습니다. 해당 snapshot을 다시 그려도 새 sample correlation이 생기지 않으므로 현재 plot은 해당 PSS panel을 unavailable로 표시합니다. 최신 PSS time-axis 변경은 같은 MATLAB release에서 42/42 테스트를 통과했고, 새 headless quick 결과에서 만든 세 PNG를 직접 확인했으며 세 FIG도 다시 열어 저장된 sample-offset trace와 최대 marker를 확인했습니다. 전체 test, quick 결과, 정확한 MAT/PNG/FIG 경로는 [검증 안내](docs/VALIDATION.md)에 기록했습니다.

## 진단 Figure 통합 전 검증 기록

아래 결과는 진단 Figure 통합 전의 기존 검증 기록입니다. 2026-11-12 MATLAB R2026a Update 5에서 당시 전체 suite가 20/20 통과했으며, 구성은 core 5/5, estimation 9/9, experiment 6/6이었습니다. 당시 quick 실행에서는 각 channel/SNR 조합의 search가 2/2 성공했고, 네 estimator 모두 AWGN과 TDL-B의 10 dB에서 2/2, CDL-B의 0 dB와 10 dB에서 2/2 CRC PASS를 반환했습니다. 나머지 SNR 조합은 0/2였습니다. SNR별 2회만 수행한 smoke 결과이므로 benchmark나 안정된 통계 추정으로 해석하지 않습니다.

최종 quick artifact는 다음 파일입니다. MAT profile의 `Kssb=12`, MAT/CSV의 seed와 configuration, CSV의 36개 summary row, PNG의 세 channel panel과 축 및 legend를 확인했습니다.

- MAT: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_160228_881.mat`
- CSV: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_160228_881.csv`
- PNG: `results/matlab_ssb/nrssb_lgu_snr-10_to_10_n3_t2_seed20261112_20261112_160228_881.png`



## 내 연구 의도

7 GHz에서 좁은 빔 이득 없이 넓은 빔 $ L=4 \sim16 $  으로 초기 탐색하므로 **단일 SSB SNR이 급락**함

극저SNR 워터폴 구간에서 LS+1D 대비 압도적인 Conditional BLER 우위 활용
