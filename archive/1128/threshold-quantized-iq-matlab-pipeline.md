---
title: "수신 IQ 이진 Threshold와 PBCH CRC 실험"
type: experiment
tags:
  - 5g-nr
  - matlab
  - iq
  - threshold
  - pbch
updated: 2026-11-17
---

# 수신 IQ 이진 Threshold와 PBCH CRC 실험

저장된 USRP 수신 IQ의 I/Q에 각각 이진 Threshold hard decision을 적용하고, 5G NR 초기 동기화와 PBCH CRC PASS 결과를 비교합니다. 재밍이나 인위적인 채널·잡음 입력은 사용하지 않습니다.

각 IQ 축의 규칙은 `x >= T`이면 `+1`, `x < T`이면 `-1`입니다. 고정 진폭 offset(`fixed`, 기본 `sweep`: `T = -0.02 : 0.002 : 0.02`)과 축별 MAD 배수(`mad`, `T = k * MAD`, 기본 `compare`: `k = -3.0 : 0.25 : 3.0`)를 모두 지원하며, `run_threshold_experiment("compare")`로 3사(`kt`, `skt`, `lgu`) 비교 실험을 실행합니다.

구현 및 실행 안내는 [실험 디렉터리 README](experiments/threshold_quantized_iq/README.md), 세부 설계는 [실험 설계서](experiments/threshold_quantized_iq/docs/experiment-design.md), 변경 규칙과 실행 harness는 [실험 전용 AGENTS.md](experiments/threshold_quantized_iq/AGENTS.md)에 있습니다.
