# OFDM 채널 추정(Channel Estimation) 딥러닝 Baseline 모델 비교 및 구현 가이드

다음은 OFDM 시스템의 채널 추정(Channel Estimation) 성능 비교를 위해 학계 및 3GPP 물리계층 연구에서 표준 Baseline으로 사용되는 3가지 경량 딥러닝 모델(ReEsNet, DNN, 경량 DnCNN)의 아키텍처 및 구현 명세입니다. 이 명세를 바탕으로 모델 구현, 학습 파이프라인 구축 및 기존 LS/LMMSE 기법과의 성능(NMSE, BLER) 비교 시뮬레이션을 진행해 주세요.

## 1. 경량 ResNet 기반 Baseline: ReEsNet (가장 추천)

* **참고 논문:** L. Li et al., *"Deep Residual Learning Meets OFDM Channel Estimation,"* IEEE Wireless Communications Letters, 2019.

* **구조적 특징:** 기존 초해상도(Super-Resolution) 기반 모델인 ChannelNet의 과도한 연산량을 줄이기 위해 제안된 경량화 모델입니다. 파일럿 위치에서 추정한 저해상도 LS 채널 행렬($\hat{\mathbf{H}}_{\text{LS}, p}$)을 입력받아, 전처리 보간 없이 네트워크 내부에서 특징을 추출한 뒤 마지막 단의 전치 합성곱(Transposed Convolution)으로 전체 시간-주파수 자원 격자(Resource Grid) 크기로 업샘플링합니다.

* **구현 세부 스펙:**

  * **입력(Input):** 파일럿 위치의 실수부와 허수부를 채널 차원으로 분리한 텐서 ($N_{p,f} \times N_{p,t} \times 2$)

  * **백본(Backbone):**

    1. 초기 특징 추출층: `3x3 Conv`

    2. 잔차 블록: 4개의 `Residual Block` (각 블록은 `Conv` + `ReLU` + `Conv` + `Skip Connection`으로 구성)

    3. 글로벌 잔차 연결: `Global Residual Connection`

  * **업샘플링(Upsampling):** `Transposed Conv` (또는 `Bilinear Upsampling` + `Conv`)를 통해 전체 부반송파 및 심볼 크기($N_f \times N_t \times 2$)로 복원

  * **특징 및 장점:** 파라미터 수가 약 5만 개 수준으로 매우 가벼우며, 시간-주파수 축에 희소(Sparse)하게 배치된 파일럿 구조(예: 5G NR PBCH/PDSCH DMRS)에서 LMMSE에 근접하거나 상회하는 NMSE 성능을 보입니다.

## 2. 순수 DNN(MLP) 기반 Baseline: Ye et al. (2018)

* **참고 논문:** H. Ye, G. Y. Li, and B.-H. Juang, *"Power of Deep Learning for Channel Estimation and Signal Detection in OFDM Systems,"* IEEE Wireless Communications Letters, 2018.

* **구조적 특징:** 무선통신 물리계층에 딥러닝을 도입한 초기 표준 레퍼런스로, 복잡한 CNN 대신 다층 퍼셉트론(Fully Connected DNN)을 사용하여 수신 신호에서 직접 채널 응답 또는 송신 심볼을 추정합니다.

* **구현 세부 스펙:**

  * **입력(Input):** 수신된 파일럿 심볼(또는 LS 추정치)과 데이터 심볼의 실수/허수부를 1차원 벡터로 평탄화(Flatten)하여 입력

  * **백본(Backbone):** 3개의 은닉층(Hidden Layers)으로 구성된 MLP 구조 (예: 뉴런 수 `500 – 250 – 120`, 활성화 함수 `ReLU`) 및 출력층(`Linear`)

  * **특징 및 한계:** 구현이 직관적이고 연산 구조가 단순하여 초기 벤치마크 비교군으로 적합합니다. 단, 입력 차원이 커질수록 파라미터 수가 급증하므로 자원 영역이 작거나 부반송파 블록 단위로 분할하여 학습시킬 때 효과적입니다.

## 3. 2D 보간 + 경량 CNN 결합 Baseline: 경량화 ChannelNet (DnCNN 변형)

* **참고 논문:** M. Soltani et al., *"Deep Learning-Based Channel Estimation,"* IEEE Communications Letters, 2019.

* **구조적 특징:** 2차원 시간-주파수 채널 그리드를 하나의 2D 이미지로 간주합니다. 먼저 파일럿 위치의 LS 추정치를 2D 선형/스플라인 보간(Interpolation)하여 전체 그리드 크기의 거친(Coarse) 채널 맵을 만든 뒤, 경량 CNN으로 잡음과 보간 오차를 제거합니다.

* **구현 세부 스펙 (경량화 버전):**

  * 원 논문은 SRCNN(3층 Conv)과 DnCNN(15–20층 Conv)을 직렬로 연결하여 연산량이 큽니다.

  * 실제 경량 Baseline 구현 시에는 앞단의 2D 보간(`Bilinear` 또는 `Spline`) 이후 DnCNN 블록만 5–7개 층(`3x3 Conv` + `BatchNorm` + `ReLU`, 필터 수 32–64개)으로 축소하여 잔차 잡음(Residual Noise)만 예측하도록 구성합니다.

## 4. 모델별 핵심 스펙 비교 요약

| 구분 | Ye et al. (DNN) | 경량 DnCNN (Interpolate + CNN) | ReEsNet (경량 ResNet) | 
| ----- | ----- | ----- | ----- | 
| **입력 형태** | 1D 벡터 (파일럿 LS 추정치) | 2D 그리드 (보간된 전체 LS 맵) | 2D 그리드 (보간 없는 파일럿 LS 맵) | 
| **핵심 연산** | Fully Connected (MLP) | 3×3 Conv + Residual Learning | ResBlock + Transposed Conv | 
| **주파수/시간 상관성 반영** | 제한적 (가중치 학습에 의존) | 우수 (2D 로컬 필터링) | 매우 우수 (다중 스케일 특징 추출) | 
| **파라미터 및 연산 복잡도** | 입력 크기에 비례하여 급증 | 중간 (전체 그리드 해상도 연산) | 낮음 (저해상도에서 특징 추출) | 

## 5. 공통 구현 및 평가 가이드라인

1. **데이터 텐서 변환:** 복소수 채널 $\mathbf{H} \in \mathbb{C}^{N_f \times N_t}$는 실수부(Real)와 허수부(Imaginary)를 분리하여 2채널 실수 텐서 $\mathbb{R}^{N_f \times N_t \times 2}$ (PyTorch 기준 `[Batch, 2, N_f, N_t]`)로 처리합니다.

2. **손실 함수 (Loss Function):** 채널 추정의 표준 지표인 평균 제곱 오차(MSE)를 사용합니다.
   

   $$
   \mathcal{L}_{\text{MSE}} = \frac{1}{N} \Vert{}\mathbf{H} - \hat{\mathbf{H}}\Vert{}_F^2
   $$

3. **성능 평가 지표:**

   * SNR 구간별 **NMSE (Normalized Mean Square Error)**

   * 등화 및 복조 후의 **BLER (Block Error Rate)** 또는 **BER (Bit Error Rate)**

   * 모델 경량화 입증을 위한 **파라미터 수(Parameters)** 및 **연산량(FLOPs)** (기존 LS, LMMSE와 비교)