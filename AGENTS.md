# AGENTS.md

## WORKSPACE

- `NRdump`: `USRP B210` 으로 실제 측정한 기지국 SSB 동기 신호 (40ms)
- `NRdump\*.json`: 실제 측정 할 때 무선 파라미터
- `configs`: 실험 조합별 설정 (`144 RE` vs `398 RE`, `single_ssb` vs `multi_burst`)
- `src/standard`: 3GPP 표준 `SSB`, `PBCH`, `DM-RS` 자원 매핑 및 시퀀스 생성
- `src/data`: 40ms 프레임·채널 실현 단위 Split(Data Leakage 방지) 및 채널 데이터 생성
- `src/features`: 모델 입력 생성기 (`144 RE` vs `398 RE` 가상 파일럿, 단일 vs 다중 버스트)
- `src/baselines`: 공정 비교용 고전 채널 추정기 (`LS`, `LMMSE`)
- `src/models`: DL 채널 추정 모델 (단일 스냅샷용 / 다중 버스트용)
- `src/eval`: `NMSE`, `Conditional/Overall BLER`, `PSS/SSS MDR` 평가
- `scripts`: 데이터 생성, 학습, 평가, Ablation 비교 실행 스크립트
- `tests`: 3GPP 규격, Data Leakage 방지, Baseline 정합성 단위 테스트
- `results`: 버전별 체크포인트, 수치 CSV, 비교 플롯

## 권장사항

- 사용자가 결정하지 않는 사항을 구현할 때 물어보기 (/grill-me)
- 코딩 할 때 /orchestration 이용해서 반복적인 코딩은 `Hydrogen(Medium)`, lint 역할은 `Neon(Medium)` 등 orca orchestration worker-start 호출 시 --model 플래그로 역할별 모델을 명시적으로 전달하도록 지정하여 각 worker 에게 맞는 모델을 부여한다.
- Seed 는 기본적으로 42 고정.

## 구현 목표

- `SSB` `PBCH` `DM-RS` 를 이용한 AI/ML based 초기 접속 채널 추정
- 채널 추정을 제일 우선 순위로 하여 모델에 학습 할 채널 환경을 구성한다.
- 데이터는 여러 환경에서 Generalized 될 수 있도록 한다.
- 모든 결정 사항에는 reference 의 논문을 찾아야 하고, abstract 만 검토하는 것이 아니라 논문 안의 세부사항이 필요하며 논문 원본을 사용자에게 요청한다.

## 금지 사항

- `NRdump` 및 `NRdump/*.json` 원본 파일을 직접 수정, 덮어쓰기, 삭제하지 않는다.
- \\archive 폴더 내 있는 파일은 지시사항이 있지 않는 한 수정 및 읽기 대상에서 제외함.
- Train/Validation/Test 분할 시 동일 40ms 프레임이나 동일 채널 실현에서 나온 샘플을 섞어 Data Leakage를 유발하지 않는다.
- `SSB`, `PBCH`, `DM-RS`의 3GPP 표준 자원 매핑 및 시퀀스 생성 규격을 임의로 단순화하거나 하드코딩하지 않는다.
- 채널 환경 파라미터(SNR, 도플러, 지연 확산 등)를 단일 환경에 고정하여 일반화 성능을 저해하지 않는다.
- 논문의 Abstract만 보고 세부 수식이나 하이퍼파라미터를 추측하여 구현하지 않으며, 반드시 원본 논문을 사용자에게 요청해 세부 사항을 확인한다.
- 전통적 채널 추정 기법(LS, LMMSE)과의 공정한 비교 기준 없이 단독 성능 지표만으로 모델 성능을 평가하지 않는다.