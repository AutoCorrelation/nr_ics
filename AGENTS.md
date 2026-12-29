# AGENTS.md

## WORKSPACE

- `references/`: 로컬 참고 논문 마크다운·원본 PDF·Figure 에셋 디렉터리 (**Read-Only**)
- `NRdump/`: `USRP B210` 실측 기지국 40ms SSB 동기 신호 (`*_40ms.dat`, `*_40ms.json`, **Read-Only**)
- `docs/`: 온디맨드 구현·실험·하네스 상세 문서 디렉터리
- `configs/`: 실험·채널·모델·SNR·USRP 하네스 설정 JSON 디렉터리
- `data/`: Git 제외 채널 시퀀스 및 학습/평가 캐시(`.pt`/`.h5`/`.npz`)
- `models/`: 학습된 체크포인트, 추출 선형 필터, 저랭크 인자 저장 디렉터리
- `reports/`: 평가 수치 CSV/JSON 리포트, 마크다운 요약 및 `figures/` 그래프
- `results/`: Ablation 및 진단 실험 출력(`csv`/`json`/그래프/리포트) 디렉터리
- `c_port/`: 순수 Linux C11 / OpenAirInterface5G(OAI) 포팅 코드, 가중치(`.bin`/`.h`), 골든 벡터 테스트
- `src/utils/`: 공통 유틸리티 (`seed=42` 고정, PyTorch CUDA / Sionna `cuda:0` 디바이스, JSON 설정, 로깅)
- `src/standard/`: 3GPP TS 38.211/38.212 기반 GPU-native `SSB`(`240×4`), `PBCH`(`432 RE`), `PBCH DM-RS`(`144 RE`, QPSK Gold, $v = \mathrm{PCI} \bmod 4$) 및 BCH/PBCH Polar 체인
- `src/data/`: Sionna 2.2+ GPU 3GPP TDL 채널·시나리오 생성기 및 시간순/실현 단위 Zero-Leakage 데이터셋 분할기
- `src/baselines/`: 고전 채널 추정기(`LS`, `OAI filt8`, `Plug-in/Mismatched 2D-LMMSE`, `1D-LMMSE`) 및 이론적 하한 참고치(`Oracle`/`Empirical 2D-LMMSE`)
- `src/models/`: PyTorch 채널 추정 모델(`ammse`, `ra_ammse`, `mixers`, `lightweight_ce`, `delay_ce`, `ce_vit`) 및 복소 손실 함수
- `src/eval/`: NMSE/BLER/EVM, FLOPs/지연시간 복잡도, 학습·평가 러너(`runner`, `step1_runner`, `low_snr_sim`)
- `scripts/`: 데이터 생성, 학습, 평가, 시각화, C 가중치 export CLI 진입점
- `tests/`: `pytest` 단위·통합 테스트 스위트
- `pyproject.toml`, `.venv/`: `uv` 기반 Python 3.11 + PyTorch CUDA + Sionna 2.2+ 환경 (TensorFlow 미사용)

## 온디맨드 상세 문서 (필요 시에만 읽기)

| 작업 맥락 | 문서 |
| :--- | :--- |
| SSB 비대칭 파일럿 적응, A-MMSE / RA-A-MMSE 모델 구조·수식·메모리 디코더 설계 | `docs/ssb_ammse_adaptation.md` |
| Phase 1 / Phase 2 실험 로드맵, Baseline 공정 비교 기준, `references/` 논문 목록 | `docs/experiment_roadmap.md` |
| USRP n78 Step 1/2 하네스, Low-SNR 경량 CE 시뮬레이션 기준, `NRdump` 실측 후처리 파이프라인 | `docs/usrp_nrdump_spec.md` |

## 작업 규칙

- 사용자가 결정하지 않은 사항을 구현할 때 물어보기 (`/grill-me`).
- 코딩 할 때 `/orchestration`을 이용해서 반복적인 코딩은 `Hydrogen(Medium)` (`--model gemini-4-hydrogen-medium`), lint/리뷰 역할은 `Neon(Medium)` (`--model gemini-4-neon-medium`) 등 `orca orchestration worker-start` 호출 시 `--model` 플래그로 역할별 모델을 명시적으로 전달한다.
- Seed는 기본적으로 `42` 고정.
- 모든 설계·수식·하이퍼파라미터 결정 시 `references/` 내 논문 본문과 원본 레포 코드를 끝까지 대조하며, `references/`에 없는 외부 논문이 필요한 경우 Abstract만 보고 추측하지 않고 사용자에게 원본 논문을 요청한다.

## 금지 사항

- `NRdump/`(`*.dat`, `*.json`) 및 `references/` 내 원본 논문·에셋 파일을 직접 수정, 덮어쓰기, 삭제하지 않는다.
- Train/Validation/Test 분할 시 시간적으로 연속된 평가 구간이나 동일 채널 실현(`realization_id`) / 동일 40ms 캡처에서 나온 샘플을 섞어 Data Leakage를 유발하지 않는다 (원 논문의 시간순 Test 분리 원칙 준수).
- 3GPP TS 38.211 `SSB`, `PBCH`, `PBCH DM-RS` 규격(특히 심볼 2 중앙 SSS 구간으로 인한 `60 + 24 + 60 = 144 RE` 비대칭 DM-RS 배치, QPSK Gold 시퀀스, `v = PCI mod 4` 오프셋)을 임의의 균일 파일럿으로 왜곡하지 않는다.
- Phase 1은 통제된 `1T1R` OFDM 도메인 3GPP TDL 및 고정 PCI로 단순화해 시작하되, 향후 다중 PCI·다중 채널·Phase 2 확장이 불가능하도록 매직 넘버를 모델 내부에 하드코딩하지 않는다 (그리드 크기 $N, M$, 파일럿 인덱스 $\mathcal{P}$, PCI 등을 설정 기반으로 주입).
- 논문의 Abstract만 보고 세부 수식이나 하이퍼파라미터를 추측하여 구현하지 않으며, 반드시 `references/`의 전문(수식·알고리즘)을 확인하거나 없는 논문은 사용자에게 원본을 요청한다.
- 전통적 채널 추정 기법(`LS`, `Plug-in/Mismatched 2D-LMMSE`, `1D-LMMSE`) 및 이론적 하한 참고치(`Oracle LMMSE` — 실용 경쟁 모델이 아닌 Lower-bound Reference로 명시)와의 공정한 비교 없이 단독 지표만으로 모델 성능을 평가하지 않는다.
- `NRdump` 실측 후처리 시 개별 심볼/부반송파별 $|r_p|$ 정규화를 수행하지 않는다 (단일 스칼라 $\sqrt{P_{\mathrm{est}}}$ 동시 정규화 절차는 `docs/usrp_nrdump_spec.md` 참조).
