# IQ Threshold 실험 harness

이 디렉터리의 코드를 수정하거나 실험을 실행하기 전에 이 문서와 [README.md](README.md), [실험 설계서](docs/experiment-design.md)를 읽습니다.

## 실험 계약

- `NRdump`의 저장 IQ만 입력으로 사용합니다. capture 파일은 수정하지 않습니다.
- I와 Q를 각각 `+1/-1` binary hard decision으로 처리합니다.
- 비교 규칙은 `x >= T → +1`, `x < T → -1`입니다. 0 출력은 없습니다.
- `ThresholdType`이 `"fixed"`이면 정규화된 I/Q 진폭에 고정 offset `T`를 적용하고(기본 `sweep`: `-0.02:0.002:0.02`), `"mad"`이면 각 20 ms 구간의 축별 MAD에 배수 `k`를 곱한 `T_I = k * MAD(I)`, `T_Q = k * MAD(Q)`를 적용합니다(기본 `compare`: `-3.0:0.25:3.0`).
- 구간별 DC 제거, AGC 정규화, 재밍, 잡음, 별도 채널 왜곡을 넣지 않습니다.
- 각 처리 조건에서 동기화와 PCI/SSB index 검색을 다시 수행합니다. 원본 입력의 검출값을 정답으로 재사용하지 않습니다.
- 동기화 실패도 CRC 성공률 분모에 포함합니다. CRC PASS와 목표 셀 일치를 별도 기록합니다.
- `baseline`, `quick`, `sweep`의 비교 범위와 제한은 실험 설계서에 맞춥니다.

## 디렉터리 구성

| 경로 | 책임 |
| --- | --- |
| `run_threshold_experiment.m` | 사용자가 호출하는 실행 진입점입니다. |
| `+tqiq/default_config.m` | profile과 기본 매개변수를 정의합니다. |
| `+tqiq/load_capture.m` | IQ 파일과 JSON을 읽고 형식을 확인합니다. |
| `+tqiq/quantize_iq.m` | I/Q 이진 Threshold 연산을 담당합니다. |
| `+tqiq/receive.m` | 기존 `nrssb` 수신기와 PBCH decoder를 연결합니다. |
| `+tqiq/run.m` | profile 반복, 결과 집계, 산출물 기록을 담당합니다. |
| `+tqiq/plot_results.m` | CRC count Figure를 작성합니다. |
| `docs/experiment-design.md` | 알고리즘, 지표, 실행 매트릭스와 해석 범위를 기록합니다. |
| `docs/validation.md` | 실제 실행과 검증 상태를 기록합니다. |
| `tests/test_threshold_quantized_iq.m` | Threshold 규칙 및 capture 회귀 검사를 보관합니다. |

## 실행 절차

MATLAB R2026a와 5G Toolbox를 사용합니다. 저장소 루트에서 다음 순서로 실행합니다.

```matlab
addpath(fullfile(pwd,"experiments","threshold_quantized_iq"));
baseline = run_threshold_experiment("baseline");
quick = run_threshold_experiment("quick");
```

`quick` 결과를 확인한 뒤 전체 sweep을 실행합니다.

```matlab
sweep = run_threshold_experiment("sweep");
```

다른 사업자와 profile을 실행하려면 기본 설정을 복사해 명시적으로 바꿉니다.

```matlab
config = tqiq.default_config("sweep");
config.Operators = ["kt" "skt" "lgu"];
results = run_threshold_experiment(config);
```

## 변경 및 기록 규칙

- Threshold 의미를 바꾸면 `quantize_iq.m`, `default_config.m`, 이 README, 실험 설계서, 테스트를 같은 변경에서 갱신합니다.
- 결과 CSV의 열 이름을 바꾸면 `docs/validation.md`와 결과 해석을 함께 갱신합니다.
- 실행마다 새 output 디렉터리를 생성하고 `config.json`, `sources.json`, `trials.csv`, `summary.csv`, `results.mat`, Figure를 보존합니다. 기존 결과를 덮어쓰지 않습니다.
- 실패를 조용히 건너뛰지 않습니다. 각 구간의 검색 실패는 결과 테이블에 남기고, 코드 오류는 실행 오류로 전달합니다.
- 짧은 capture의 PASS count를 일반 수신 성공 확률로 표현하지 않습니다.
- 검증 결과를 문서화할 때 실행한 MATLAB 명령, 버전, 입력 capture, 요약 결과를 기록합니다. 실행하지 않은 검증은 통과로 표시하지 않습니다.
