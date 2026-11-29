# 수신 IQ Threshold hard-decision 실험

실측 IQ의 I와 Q에 각각 이진 Threshold를 적용한 뒤, 기존 NR 초기 동기화 수신기로 PBCH CRC PASS를 확인합니다. 각 출력 축은 `+1` 또는 `-1`입니다. 입력 capture에 추가 신호나 채널 변형을 적용하지 않습니다.

실험 규칙과 단계별 실행 조건은 [실험 설계서](docs/experiment-design.md)에, 실제 측정 기록은 [검증 기록](docs/validation.md)에 있습니다. 실험 코드를 수정하는 agent는 먼저 [AGENTS.md](AGENTS.md)를 읽습니다.

## 디렉터리 구조

```text
threshold_quantized_iq/
├── AGENTS.md                    # 실험 harness 및 변경 규칙
├── README.md                    # 실행 안내와 파일 구성
├── run_threshold_experiment.m   # MATLAB 실행 진입점
├── +tqiq/                       # 로더, 양자화, 수신, 집계, plotting
├── docs/                        # 설계와 검증 기록
└── tests/                       # MATLAB function-based tests
```

결과는 저장소의 `results/threshold_quantized_iq/` 아래 실행별 디렉터리에 기록합니다. 실행 디렉터리 이름은 UTC 시각, 사업자, profile을 포함하며 재실행으로 기존 결과를 덮어쓰지 않습니다.

## 실행

MATLAB R2026a와 5G Toolbox가 필요합니다. 저장소 루트를 MATLAB 현재 폴더로 지정하고 실행합니다.

```matlab
addpath(fullfile(pwd,"experiments","threshold_quantized_iq"));

% 원본 수신 IQ의 CRC 기준선
baseline = run_threshold_experiment("baseline");

% 빠른 비교: T = [-0.02 -0.01 0 0.01 0.02]
quick = run_threshold_experiment("quick");

% 고정 진폭 전체 sweep: T = -0.02:0.002:0.02
sweep = run_threshold_experiment("sweep");

% 3사(KT/SKT/LGU) 고정 진폭 vs MAD 배수 비교 실험
compare = run_threshold_experiment("compare");
```

40 ms capture를 기본 20 ms 구간 두 개로 나누므로 KT 기준 시도 수는 `baseline` 2회, `quick` 12회, `sweep` 44회입니다. `compare` 모드는 `kt`, `skt`, `lgu` 3사에 대해 `none`(1), `fixed` 21개, `mad` 25개 조건을 실행하여 총 282회를 수행합니다. 각 시도에서 동기화와 PCI/SSB index 검색을 새로 수행합니다.

### Threshold 정의

각 축 샘플 `x`는 `x >= T`이면 `+1`, `x < T`이면 `-1`로 바꿉니다. `ThresholdTypes` 설정에 따라 두 가지 방식을 지원합니다.

- `"fixed"`: `/32768`로 정규화된 I/Q 진폭에 직접 적용하는 고정 offset (`T_I = T_Q = T`)
- `"mad"`: 현재 구간 각 축의 중앙값 절대 편차 `MAD(x) = median(|x - median(x)|)`에 배수 `k`를 곱한 축별 threshold (`T_I = k * MAD(I)`, `T_Q = k * MAD(Q)`)

```text
q_I = +1 if I >= T_I, else -1
q_Q = +1 if Q >= T_Q, else -1
```

따라서 `T=0` 또는 `k=0`이면 부호 hard decision이 되고, 음/양 값으로 0 주변의 미세 offset 민감도를 비교합니다. 자세한 규칙과 평가 한계는 실험 설계서를 확인합니다.

### 설정 변경

```matlab
config = tqiq.default_config("compare");
config.Operators = ["kt" "skt" "lgu"];
config.ThresholdTypes = ["fixed" "mad"];
config.Thresholds = (-20:2:20) / 1000;
config.MADMultipliers = (-12:1:12) / 4;
results = run_threshold_experiment(config);
```

지원 사업자는 `kt`, `skt`, `lgu`입니다. 단일 capture 파일은 두 구간을 만들지 못할 수 있으므로 `WindowDurationMs`를 입력 길이에 맞춰 설정합니다.

## 결과 파일

각 실행 디렉터리에는 다음 자료가 생성됩니다.

| 파일 | 내용 |
| --- | --- |
| `trials.csv` | 구간과 Threshold 조건별 동기화·CRC 결과입니다. |
| `summary.csv` | 조건별 시도 수, 검색 성공 수, CRC PASS 수입니다. |
| `results.mat` | 설정, 입력 요약, 전체 결과, 복호화 정보를 포함합니다. |
| `config.json` | 사용한 실험 설정입니다. |
| `sources.json` | 입력 경로, 메타데이터, 파일 크기와 수정 시각입니다. |
| `crc_summary.png` | 기준선과 Threshold sweep의 CRC PASS 수입니다. |

한 capture에서 두 구간만 검사한 PASS count는 해당 파일에서 관측한 결과입니다. 독립된 RF 표본의 성공 확률로 해석하지 않습니다. 동기화 실패도 전체 시도 수 분모에 포함합니다.
