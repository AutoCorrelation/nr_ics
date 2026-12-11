- 패치 크기 ($P_f \times P_t$)  = {12×4 (Full-Time), 8×4 (Full-Time) }
- 손실 함수 마스킹: 학습 MSE 손실을 전체 960 RE가 아니라 실제 등화에 쓰이는 432개 PBCH 데이터 RE(또는 PBCH+DM-RS 576 RE) 마스크 $\mathcal{M}_{\text{PBCH}}$ 위에서만 계산, PBCH 위치(432 RE 또는 576 RE)만 출력
- num_layers = {1, 2, 4}
- CLS 용도: Layer 1에서 전체 그리드(398 RE)의 잡음 플로어와 주파수 상관 길이를 요약해 암묵적 SNR, RMS 지연 확산($\tau_{\text{rms}}$), 도플러($f_d$), 잔류 STO/CFO 위상 기울기를 단일 벡터 $z_{\text{cls}} \in \mathbb{R}^{d_{\text{model}}}$에 집약
- Register 토큰: $M = 2 \sim 4$개 Register 토큰은 학습 시 어떤 보조 손실도 걸지 않고 최종 출력 헤드 직전에 완전히 폐기(Discard)합니다.

---

## Feedback

1. Table 5 음수 $R^2$ (Delay_Spread, Doppler) 코드 점검 (최우선, 1분 소요):eval 코드에서 Z-score 역정규화 시 log(DS)에 exp()를 적용하는 순서, 혹은 Train 통계 평균/표준편차의 인덱스 매핑이 어긋나지 않았는지 먼저 점검하세요. 정상 구현인데도 $R^2 \approx -1.2$가 나온 것이라면 100% 식별 불가 타깃에 대한 300 에폭 과적합이 확정됩니다.

2. Stage C 원인 확정용 미니 Ablation 2런 (선택, ~3분 소요):8x4_L4_reg4 (순수 Register 4개, [CLS] 완전 제거): L=4에서 Edge_Guard 이상치(1.35%)를 깔끔하게 흡수해 -21.80 dB와 실측 -8.78 dB를 추가로 경신할 수 있는지 확인합니다.8x4_L4_cls2_reg4 ([CLS] 타깃을 식별 가능한 [SNR, STO] 2종으로 축소 + $\lambda_{\text{aux}}=0.01$): 독성 타깃 3종을 제거했을 때 [CLS]의 순수 이득을 확인합니다.