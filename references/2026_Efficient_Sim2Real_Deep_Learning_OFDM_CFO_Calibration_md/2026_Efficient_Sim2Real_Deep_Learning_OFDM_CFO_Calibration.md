---
title: Efficient Sim2Real Deep Learning for Device-Specific OFDM Frequency Offset Calibration
authors:
- Chaojie Gu
- Jingze Zheng
- Haoran Shi
- Yichuan Yang
- Shibo He
- Zhiguo Shi
venue: IEEE Transactions on Wireless Communications, Vol. 25, pp. 19355-19366
year: 2026
identifier: doi:10.1109/TWC.2026.3707555
source_pdf: Efficient_Sim2Real_Deep_Learning_for_Device-Specific_OFDM_Frequency_Offset_Calibration.pdf
pages: 12
ingested_at: '2026-12-17'
type: paper
status: raw
tags:
- paper
- frequency-offset
- DNN
- hardware-calibration
- OFDM
- SDR
- Sim2Real
- transfer-learning
figures:
- id: fig1
  label: Fig. 1
  page: 4
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig1.png
  caption: 'Fig. 1. Sim2Real framework for frequency offset estimation.'
- id: fig2
  label: Fig. 2
  page: 6
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig2.png
  caption: 'Fig. 2. Comparison of estimation error distributions between conventional CP-based method and proposed Sim2Real framework across different SNR levels relevant to practical deployments.'
- id: fig3
  label: Fig. 3
  page: 8
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig3.png
  caption: 'Fig. 3. PCA of High-Dimensional Features in 3 datasets.'
- id: fig4
  label: Fig. 4
  page: 9
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig4.png
  caption: 'Fig. 4. DQPSK transmission scheme for robust demodulation in phase-ambiguous IoT channels.'
- id: fig5
  label: Fig. 5
  page: 9
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig5.png
  caption: 'Fig. 5. Heterogeneous SDR platforms used for fine-tuning and evaluation, representing different IoT device classes.'
- id: fig6
  label: Fig. 6
  page: 9
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig6.png
  caption: 'Fig. 6. The BER performance of DNN with different numbers of fine-tuning frames.'
- id: fig7
  label: Fig. 7
  page: 10
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig7.png
  caption: 'Fig. 7. Demodulation results after frequency offset compensation across heterogeneous SDR platforms, demonstrating the effectiveness of the proposed approach for IoT device calibration.'
- id: fig8
  label: Fig. 8
  page: 10
  file: assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig8.png
  caption: 'Fig. 8. BER analysis across multiple CFO estimation algorithms under IoT-relevant channel conditions.'
---

# Efficient Sim2Real Deep Learning for Device-Specific OFDM Frequency Offset Calibration

**Chaojie Gu** (Senior Member, IEEE), **Jingze Zheng** (Graduate Student Member, IEEE), **Haoran Shi** (Graduate Student Member, IEEE), **Yichuan Yang** (Graduate Student Member, IEEE), **Shibo He** (Senior Member, IEEE), and **Zhiguo Shi** (Fellow, IEEE)

*IEEE Transactions on Wireless Communications*, Vol. 25, pp. 19355–19366, 2026  
Digital Object Identifier: `10.1109/TWC.2026.3707555`

> **Footnote / Funding & Affiliations:** Received 17 January 2026; revised 8 April 2026 and 9 May 2026; accepted 19 June 2026. Date of publication 3 July 2026; date of current version 9 June 2026. This work was supported in part by the National Science Fund of China under Grant 62302439 and Grant U23A20296 and in part by the Key Research and Development Program of Zhejiang Province under Grant 2025C02043. An earlier version of this paper was presented at the IEEE GLOBECOM, 2025 [DOI: 10.1109/GLOBECOM59602.2025.11432573]. The associate editor coordinating the review of this article and approving it for publication was E. Balevi. *(Corresponding author: Jingze Zheng.)*  
> Chaojie Gu, Haoran Shi, Yichuan Yang, and Shibo He are with the College of Control Science and Engineering, Zhejiang University, Hangzhou 310027, China (`gucj@zju.edu.cn`, `22260110@zju.edu.cn`, `12532064@zju.edu.cn`, `s18he@zju.edu.cn`).  
> Jingze Zheng is with the College of Information Science and Electronic Engineering, Zhejiang University, Hangzhou 310027, China (`3190103366@zju.edu.cn`).  
> Zhiguo Shi is with the International Research Center for Information Science and Electronic Engineering, Zhejiang University, Hangzhou 310027, China (`shizg@zju.edu.cn`).

## Abstract

Frequency offset estimation in Orthogonal Frequency Division Multiplexing (OFDM) systems suffers from performance degradation across heterogeneous software-defined radio (SDR) devices due to uncalibrated hardware impairments, especially when a low-cost SDR device is used as a receiver. Existing deep neural network (DNN)-based methods lack device-level adaptability, limiting their practical use in dynamic environments. This paper introduces a Sim2Real transfer learning framework for per-device frequency offset calibration, integrating simulation-based pretraining with lightweight receiver-side adaptation. A backbone DNN is first pretrained on synthetic OFDM signals emulating parametric hardware distortions such as phase noise and IQ imbalance, enabling generalized feature extraction without the need for extensive cross-device real data collection. Subsequently, only the regression layers are fine-tuned using as few as $1,000$ real OFDM frames per target device, thus preserving hardware-independent knowledge while efficiently adapting to device-specific impairments. Experimental validation across three SDR platforms (USRP B210, USRP N210, HackRF One) demonstrates a $48\%$ reduction in bit error rate compared to conventional cyclic prefix-based methods under indoor multipath propagation. The proposed framework effectively bridges the simulation-to-reality gap for robust frequency estimation, facilitating scalable and cost-effective deployment in heterogeneous communication systems.

**Index Terms:** Frequency offset, DNN, hardware calibration, OFDM, SDR.

## I. Introduction

Orthogonal Frequency Division Multiplexing (OFDM) remains the cornerstone of modern wireless systems and is widely adopted in modern communication standards such as LTE-M [2], NB-IoT [3], and future massive machine-type communications. However, due to the high sensitivity of OFDM systems to frequency offsets, numerous studies have been conducted on frequency offset estimation [4], [5], [6], [7]. In OFDM systems, frequency offsets are commonly categorized into Carrier Frequency Offset (CFO) and Sampling Frequency Offset (SFO). CFO typically arises from factors such as the Doppler effect, while SFO results from discrepancies between the sampling rates at the transmitter and receiver. For analytical convenience, both types of frequency offset are considered in a unified framework in practice. The SFO is equivalently treated as part of the frequency offset, after which joint estimation and compensation are performed. Traditional frequency offset estimators, whether pilot-aided or blind [8], often degrade significantly when deployed across diverse hardware, owing to uncalibrated RF impairments (e.g., IQ imbalance [9], oscillator drift [10], and other hardware imperfections) that uniquely distort phase rotations caused by frequency offset in each device [11], [12]. These impairments are especially pronounced in low-cost IoT nodes, where hardware variations and temperature sensitivity introduce additional offsets, undermining the reliability of IoT networks.

In conventional OFDM systems, pilot sequences are frequently employed for frequency offset estimation, where the frequency offset can be derived from the phase difference between received and transmitted pilot symbols [13]. However, the overhead introduced by pilot sequences reduces spectral efficiency and increases power consumption, which is particularly undesirable in bandwidth-limited and energy-limited IoT applications. As a result, recent research has increasingly focused on non-pilot-assisted frequency offset estimation methods that improve spectrum utilization and support more adaptive physical-layer designs [14]. Such blind schemes are especially attractive for dynamic IoT environments, where transmitters may adjust signal parameters in real time to adapt to varying channel conditions. Nevertheless, the absence of pilots introduces considerable challenges for accurate frequency offset estimation, spurring significant research in this area [15]. Among existing approaches, the cyclic prefix (CP)-based method [16], [17] exploits the inherent redundancy between the CP and the tail of the OFDM symbol, deriving the frequency offset through cross-correlation of these repeating segments. Alternatively, the covariance matrix method [18] leverages second-order statistics by analyzing structural distortions in the signal's autocorrelation properties induced by the frequency offset. However, these methods have limited capability in frequency offset calibration and often fail in scenarios with large frequency offsets (e.g., equivalent frequency offsets caused by SFO).

Recent advances in deep learning techniques have opened new pathways for frequency offset estimation [19], [20] through their ability to learn complex hardware-specific impairment patterns directly from data. Nevertheless, most existing frequency offset estimators based on deep neural network (DNN) are validated by simulation only [21], [22], [23]. According to our experiment, these estimators, following a one-size-fits-all strategy, fail to adapt to hardware variability across devices. For instance, [5] presents a CNN-Attention-DNN architecture for CFO estimation, while [24] introduces a DNN model for signal detection under joint CFO and phase noise impairments.

Therefore, we propose Sim2Real framework. It learns the paradigm of frequency offset feature extraction from synthetic datasets and then fine-tunes a few layers with real-world data to achieve device-specific frequency offset estimation. Table I shows the comparison of Sim2Real framework and related works. The complexity of a learning-based algorithm is quantified by Multiply ACcumulate operations (MACs). Although these works demonstrate improved performance under specific conditions, they do not address the essential need for device-level adaptation, which is significant for practical SDR-based communication systems with lots of low-cost and non-identical devices. Our work fills this gap through a flexible two-stage Sim2Real framework that combines simulation-based pre-training with lightweight fine-tuning for each specific device [25], founded on three key design principles:

**Table I: Comparison Between Sim2Real Frequency Offset Estimation Framework and Related Works**

| Features | AERIQ [4] | CAD [5] | Data-aid [6] | Sim2Real |
| :--- | :---: | :---: | :---: | :---: |
| pilot-free | ✓ | ✓ | ✗ | ✓ |
| SDR validation | ✓ | ✗ | ✓ | ✓ |
| learning-based | ✗ | ✓ | ✗ | ✓ |
| Per-device | ✗ | ✗ | ✗ | ✓ |
| MACs | N/A | $1.5 \times 10^7$ | N/A | $1 \times 10^6$ |

- **Simulation-driven feature learning:** We pre-train a backbone DNN model using synthetically generated OFDM signals that incorporate parametric hardware impairments, such as phase noise and IQ imbalance. This allows the model to learn generalized features characterizing distortions related to frequency offset, without requiring expensive and time-consuming cross-device data collection.
- **Lightweight device adaptation:** For each target device, only the final regression layers are fine-tuned using a small number of real-world OFDM frames (as few as $1,000$). By freezing the frontend feature extractor, the method preserves hardware-independent knowledge while efficiently adapting to device-specific RF characteristics, ensuring low memory and computational overhead suitable for receivers. Specifically, the fine-tuning step takes nearly $5 \times 10^9$ MACs, which can be completed by an NVIDIA GeForce RTX 4060 Mobile in $0.05$ seconds.
- **Receiver-centric fingerprinting:** Our design focuses on characterizing receiver-side hardware impairments exclusively, enabling robust adaptation to diverse transmitters without requiring pairwise calibration. In contrast to transmitter-oriented pre-distortion techniques [23] that require closed-loop calibration, our approach specifically targets receiver-side hardware fingerprints. Although learning transceiver-pair fingerprints could further improve estimation accuracy, such a design lacks generalizability, as it only functions with a specific transmitter-receiver combination. In general settings, where a receiver may accept data from numerous unpredictable transmitters, a receiver-centric model offers clear practical benefits. Our experiments confirm that the proposed receiver-specific design performs robustly even when various SDR devices act as transmitters.

The proposed framework offers several key advantages for OFDM systems: 1) It eliminates the need for pairwise transceiver calibration, simplifying large-scale network deployment; 2) It maintains backward compatibility through additive DNN integration with existing OFDM receivers; 3) It requires only $5$–$7\%$ additional parameters per device, minimizing memory and computation overhead; and 4) It supports lifelong adaptation through continuous fine-tuning, enabling long-term service as long as the communication environments keep stable. Experimental validation across three kinds of SDR families (USRP B210, USRP N210, and HackRF One), demonstrates a strong correlation between simulation pre-training accuracy and real-world performance, confirming the framework's viability for device-specific frequency offset estimation in heterogeneous IoT systems.

The rest of this paper is organized as follows: § II analyzes the mechanisms of device-specific frequency offset distortions. § III details the DNN architecture and transfer learning strategy. § IV presents performance benchmarks, followed by theoretical analysis in § V. § VI and § VII shows implementation and conclusion.

## II. System Model

### A. OFDM Signal Structure

Consider an OFDM system with symbol length $K$ and cyclic prefix length $G$. Let $\mathbf{s} \in \mathbb{C}^K$ denote the time-domain symbol vector before CP insertion. The complete OFDM symbol with CP can be expressed as:

$$\mathbf{x} = \begin{bmatrix} \mathbf{s}_{K-G+1:K}^T & \mathbf{s}^T \end{bmatrix}^T \in \mathbb{C}^{K+G}, \tag{1}$$

where $\mathbf{s}_{K-G+1:K}$ represents the last $G$ samples of $\mathbf{s}$. The time-domain signal experiences CFO-caused phase rotation given by:

$$\theta = \frac{\Delta f}{f_s} \cdot \frac{K}{2\pi}, \tag{2}$$

where $\Delta f$ denotes the frequency offset and $f_s$ the sampling rate.

### B. Received Signal Model

The received signal $\mathbf{r} \in \mathbb{C}^{K+G}$ after transmission through multipath channel $\mathbf{h}$ with $L$ taps can be written as:

$$\mathbf{r} = e^{j 2\pi \theta \mathbf{\Gamma}} \mathbf{H} \mathbf{x} + \mathbf{n}, \tag{3}$$

$$\mathbf{\Gamma} = \mathrm{diag}(0, 1, \dots, K+G-1)^T, \tag{3a}$$

where $\mathbf{H} \in \mathbb{C}^{(K+G) \times (K+G)}$ is the circulant channel matrix, $\mathbf{n} \sim \mathcal{CN}(\mathbf{0}, \sigma_n^2 \mathbf{I})$ represents additive white Gaussian noise, and the diagonal matrix $e^{j 2\pi \theta \mathbf{\Gamma}}$ captures cumulative CFO effects.

### C. SFO Equivalent Model

An important hardware impairment in SDR devices is the mismatch between the transmitter's and receiver's sampling clocks, quantified as the SFO. Let the ideal sampling period be $T_s = 1/f_s$, and the actual sampling period at the receiver be $T_s' = T_s(1 + \varepsilon)$, where $\varepsilon$ is the relative clock error (typically in parts-per-million, ppm). For a transmitted continuous-time baseband OFDM symbol $x(t)$, the $n$-th received sample under SFO is

$$r_{\mathrm{SFO}}[n] = x(n T_s') = x(n T_s (1 + \varepsilon)), \quad n = 0, 1, \dots, K+G-1. \tag{4}$$

Considering a baseband complex exponential component at frequency $f$ (i.e., $x(t) = e^{j 2\pi f t}$), the SFO introduces a phase shift of $2\pi f \varepsilon \cdot n T_s$. For the carrier component at $f_c$, this manifests as a common phase rotation across all samples, analogous to a carrier frequency offset (CFO). Thus, the SFO-induced phase rotation can be modeled as

$$\phi_{\mathrm{SFO}}[n] = 2\pi \cdot \varepsilon \cdot f_c \cdot n T_s, \tag{5}$$

where $f_c$ is the carrier frequency. Defining the normalized equivalent frequency offset due to SFO as

$$\theta_{\mathrm{SFO}} = \varepsilon \cdot \frac{f_c}{f_s}, \tag{6}$$

the SFO-distorted received signal can be rewritten in a form identical to CFO distortion:

$$r_{\mathrm{SFO}}[n] \approx e^{j 2\pi \theta_{\mathrm{SFO}} n} \cdot x[n] + w[n]. \tag{7}$$

For instance, when performing cross-platform experiments using a USRP B210 as the transmitter and a USRP N210 as the receiver with a nominal system sampling rate of $f_s = 1.92\text{ MHz}$ and a carrier frequency $f_c = 900\text{ MHz}$, a specific SFO-caused equivalent frequency offset arises. Given the typical clock characteristics of these devices, the receiver's actual sampling rate may differ. For USRP N210, the target sampling rate is $1.923077\text{ MHz}$ ($100\text{ MHz}$ main clock frequency with $52$ as division factor). For USRP B210, the target sampling rate is $1.92\text{ MHz}$ ($61.44\text{ MHz}$ main clock frequency with $32$ as division factor). In this case, without considering factors such as clock instability, the equivalent frequency offset caused by the SFO is $11.27\text{ kHz}$.

The total equivalent frequency offset $\theta_{\mathrm{total}}$ experienced by the receiver is the superposition of the classical CFO-caused $\theta$ and the SFO-caused equivalent frequency offset:

$$\theta_{\mathrm{total}} = \theta + \theta_{\mathrm{SFO}}. \tag{8}$$

This unification justifies treating combined oscillator drift and sampling-clock mismatch as a single composite frequency-offset parameter, which the proposed DNN estimator learns to identify directly from the received phase sequence $\mathbf{\Phi}$.

### D. CP-Based Feature Extraction

The proposed method [26], which is still widely used today, exploits the inherent CP structure through two key operations:

1. **Conjugate Multiplication:** For received CP segment $\mathbf{r}_c$ and corresponding symbol tail $\mathbf{r}_t$:
   $$\mathbf{m} = \mathbf{r}_c \odot \mathbf{r}_t^*. \tag{9}$$
2. **Phase Sequence Derivation:**
   $$\mathbf{\Phi} = \arg(\mathbf{m}) = 2\pi \theta \mathbf{I}_G + \boldsymbol{\omega}, \tag{10}$$
   where $\boldsymbol{\omega}$ contains combined noise and channel effects (e.g., multi-path effect).

### E. Problem Formulation

#### a) Conventional CP-Based Estimation

The classical approach exploits CP's phase coherence through maximum likelihood (ML) estimation:

$$\hat{\theta}_{\mathrm{ML}} = \frac{1}{2\pi} \arg(\mathbf{m}) \tag{11}$$

$$= \theta + \underbrace{\frac{1}{2\pi} \arg\left( 1 + \frac{\sum \epsilon_k}{\sum |r_t[k]|^2} \right)}_{\text{Noise perturbation term}}, \tag{11a}$$

where $\epsilon_k$ represents combined device, noise and channel distortion. This estimator suffers from two fundamental limitations:

1. **Nonlinear Squaring Loss:** The argument operation $\arg(\cdot)$ amplifies phase noise at low SNR,
2. **Single-Point Estimation:** Utilizes only the summation result, discarding per-sample phase information.

This simplification inherently neglects the noise perturbation term under the assumption of zero-mean additive noise characteristics, while deliberately omitting the non-ideal hardware-induced distortions from SDR frontends and residual channel artifacts. Such abstraction enables tractable theoretical analysis but necessitates neural network compensation in practical implementations to address unmodeled error components.

#### b) Deep Learning Reformulation

For deep learning consideration, the frequency offset estimation problem is formulated as a nonlinear regression task:

$$\hat{\theta} = \mathcal{F}_{\Theta}(\mathbf{\Phi}; \mathbf{W}), \tag{12}$$

where $\mathcal{F}_{\Theta}$ represents the deep neural network parameterized by weights $\mathbf{W}$, trained to minimize:

$$\mathcal{L}(\Theta) = \mathbb{E}\left[ (\theta - \hat{\theta})^2 \right] + \lambda \|\mathbf{W}\|_F^2. \tag{13}$$

The key challenge lies in learning robust mappings from noise-corrupted phase sequences $\mathbf{\Phi}$ under varying SNR conditions and hardware impairments.

## III. DNN Architecture and Transfer Learning Strategy

### A. Network Architecture

The proposed frequency offset estimation network, depicted in Fig. 1, employs a hybrid convolutional-fully connected structure specifically optimized for robust feature extraction under the hardware constraints and signal variability typical of OFDM systems. The architecture is designed to handle the diverse RF impairments found in low-end devices facing severe frequency offset (primarily caused by unstable sampling frequency). It maintains computational efficiency suitable for edge deployment, addressing key challenges in scalable OFDM network management.

![Fig. 1: Sim2Real framework for frequency offset estimation.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig1.png)

*Fig. 1. Sim2Real framework for frequency offset estimation.*

- **Convolutional Frontend:** The network processes phase information from raw I/Q samples through a carefully designed three-stage convolutional frontend that balances feature richness with computational overhead, a critical consideration for resource-constrained IoT receivers operating under power and processing limitations:
  1. *Feature Priming:* Initial 64-channel 1D convolution (kernel size $= 7$) with batch normalization and Gaussian Error Linear Unit (GELU) activation captures local phase patterns while maintaining gradient stability during training across diverse device characteristics common in heterogeneous IoT deployments. The GELU activation, defined as $\mathrm{GELU}(x) = x \cdot \Phi(x)$ where $\Phi(x)$ is the standard Gaussian cumulative distribution function, is chosen for its smooth, non-monotonic nonlinearity. This property facilitates superior gradient flow and training stability compared to ReLU, which is crucial under the low-SNR and variable signal conditions of IoT environments. Its probabilistic interpretation also aligns well with the stochastic nature of communication signals and noise.
  2. *Downsampling:* Strided convolution (kernel size $= 5$, stride $= 2$) progressively increases the receptive field while preserving essential temporal resolution needed to discern fine-grained frequency offset-caused phase variations in multipath channels encountered in smart city and industrial environments.
  3. *Depthwise Separation:* Factorized into efficient channel-wise spatial convolution (kernel size $= 3$) followed by pointwise fusion, this design reduces parameter count by approximately $70\%$ compared to standard convolutions, making it suitable for memory-limited hardware such as LoRaWAN end devices and NB-IoT nodes.
- **Global Pooling:** Adaptive average pooling compresses spatial dimensions while retaining device-specific signatures that are crucial for distinguishing hardware impairments across heterogeneous IoT nodes deployed in large-scale networks:
  $$\mathbf{f}_g = \frac{1}{T} \sum_{t=1}^{T} \mathbf{F}[:, t], \tag{14}$$
  where $\mathbf{F} \in \mathbb{R}^{512 \times T}$ is the final convolutional feature map. This operation provides translation invariance to symbol timing offsets common in OFDM communication systems, enhancing robustness in dynamic environments like vehicle-to-everything (V2X) communications and mobile sensor networks.
- **Regression Head:** Three fully-connected layers with progressive dimension reduction ($512 \rightarrow 256 \rightarrow 128 \rightarrow 1$) implement the final CFO estimation, optimized for deployment on hardware-constrained edge devices with limited computational resources:
  $$\hat{\theta} = \mathbf{W}_3 \sigma(\mathbf{W}_2 \sigma(\mathbf{W}_1 \mathbf{f}_g + \mathbf{b}_1) + \mathbf{b}_2) + \mathbf{b}_3, \tag{15}$$
  where $\sigma$ alternates between GELU and Sigmoid-weighted Linear Unit (SiLU) activations to balance nonlinear representation capacity with training stability. The complete training procedure, optimized for hardware-constrained deployment including intermittent connectivity and energy limitations, is summarized in Algorithm 1.

```text
Algorithm 1: DNN Training with L2 Regularization for Resource-Constrained Deployment
Require: Train set D_train, Validation set D_val, Regularization coefficient λ = 10^-4
Ensure: Optimal model parameters Θ*
 1: Initialize CNN F_Θ: He initialization for convolutional layers, bias initialized to 0.1
 2: Configure optimizer: AdamW (learning rate η = 0.001), ReduceLROnPlateau scheduler,
    Gradient Scaler, Gradient clipping threshold ||∇||_2 <= 1.0
 3: for epoch e = 1 to N_epochs do
 4:     for each mini-batch B ⊂ D_train do
 5:         Standardize input features X_b
 6:         Compute predicted CFO θ̂_b = F_Θ(X_b)
 7:         Calculate loss L = MSE(θ_b, θ̂_b) + λ ||Θ||_2^2
 8:     end for
 9:     Update learning rate scheduler, save best parameters Θ* if validation loss improves
10: end for
```

### B. Transfer Learning Strategy

The adaptation process employs a two-phase optimization strategy specifically designed to address the hardware heterogeneity and data scarcity challenges in large-scale deployments, enabling efficient deployment across diverse low-cost devices:

- **Pre-training:** The model is initially trained on a comprehensive synthetic dataset $\mathcal{D}_{\mathrm{sim}}$ containing multi-device impairment characteristics representative of commercial communication hardware platforms:
  $$\mathcal{L}_{\mathrm{pre}} = \frac{1}{|\mathcal{D}_{\mathrm{sim}}|} \sum_{(\mathbf{\Phi}_i, \theta_i) \in \mathcal{D}_{\mathrm{sim}}} \|\theta_i - \hat{\theta}_i\|_2^2 + \lambda \|\mathbf{W}\|_F^2. \tag{16}$$
  It defines an unconstrained optimization problem with an L2-regularized mean-squared error objective. The regularization term $\lambda \|\mathbf{W}\|_F^2$ can be interpreted as a soft constraint on the magnitude of the network parameters. The simulation incorporates parametric models of common communication device impairments including temperature-dependent oscillator drift, power-amplifier nonlinearities, and low-cost filter responses. Specifically, the synthetic training set incorporates further practical impairments such as timing synchronization offsets, additive white Gaussian noise, and phase noise to enhance the model's robustness under realistic operating conditions.

  Additionally, to improve model robustness against realistic channel conditions, we introduce random multipath effects during synthetic data generation. The multipath channel is modeled with the conservative parameters summarized in Table II. In the simulation-based pre-training, the wireless channel is modeled as a stochastic tapped-delay-line (TDL) multipath channel. The discrete-time baseband channel impulse response is given by
  $$h[n] = \sum_{\ell=0}^{L-1} \alpha_\ell \, \delta[n - \tau_\ell], \tag{17}$$
  where $L$ is the number of taps, $\tau_\ell$ are the integer sample delays, and $\alpha_\ell$ are the complex path gains. For each OFDM frame, we randomly generate a new channel realization with the distribution defined in Table II.

**Table II: Parameter Configuration for Random Multipath Augmentation**

| Parameter | Value |
| :--- | :---: |
| Number of Paths | 2 - 6 |
| Path Delay | 0 - 150 ns |
| Path Gain | -25 - 0 dB |

- **Fine-tuning:** During device-specific adaptation, convolutional layers $\mathbf{W}_{\mathrm{conv}}$ are frozen to preserve hardware-agnostic feature extraction knowledge, while only the fully-connected regression head is optimized using a small real-world dataset $\mathcal{D}_{\mathrm{real}}$:
  $$\mathbf{W}_{\mathrm{FC}}^* = \arg\min_{\mathbf{W}_{\mathrm{FC}}} \mathcal{L}_{\mathrm{FC}}. \tag{18}$$
  $\mathbf{W}_{\mathrm{FC}}$ denotes the parameters of the regression head and $\mathbf{W}_{\mathrm{conv}}^*$ denotes the pretrained convolutional parameters.

  A key innovation addresses the fundamental distinction between pre-training and fine-tuning phases stemming from *label uncertainty* in real-device adaptation. Unlike simulation where ground-truth frequency offset values $\theta_{\mathrm{sim}}$ are precisely known, practical SDR-transmitted signals introduce unobservable hardware perturbations $\Delta \theta_{\mathrm{hw}}$ that prevent direct supervised learning. To overcome this challenge for practical deployment, we redesign the fine-tuning loss $\mathcal{L}_{\mathrm{FC}}$ using a demodulation-guided approach:
  $$\mathcal{L}_{\mathrm{FC}} = \frac{1}{|\mathcal{D}_{\mathrm{FC}}|} \sum_{\mathcal{D}_i \in \mathcal{D}_{\mathrm{FC}}} \|f_D(\mathcal{D}_i) - S_t\|^2, \tag{19}$$
  where $f_D$ represents the OFDM demodulation function determined by standard OFDM configurations (symbol length, CP length, subcarrier modulation), and $S_t$ represents the known transmitted symbols. Let $\mathbf{W}_{\mathrm{FC}}^{(k)}$ denote the FC parameters at iteration $k$. Using AdamW with mini-batch stochastic gradients, the recursive update is
  $$\mathbf{W}_{\mathrm{FC}}^{(k+1)} = \mathbf{W}_{\mathrm{FC}}^{(k)} - \eta_k \nabla_{\mathbf{W}_{\mathrm{FC}}} \mathcal{L}_{\mathrm{FC}}\left(\mathbf{W}_{\mathrm{FC}}^{(k)}\right), \tag{20}$$
  while the convolutional parameters $\mathbf{W}_{\mathrm{conv}}$ remain frozen. This indirect supervision enables effective adaptation without requiring precise frequency offset labels, making it practical for practical deployment scenarios where ground-truth frequency offset measurements are often unavailable in field devices.

We summarize the three phases of our Sim2Real framework as follows. First, the network is pre-trained entirely on synthetic OFDM signals, where the true frequency offset is known. Second, for each target SDR device, we freeze the convolutional layers and fine-tune only the regression head using $1,000$ real OFDM frames collected from that device. Because the true frequency offset is unknown in real hardware, fine-tuning uses a demodulation-guided loss based on known transmitted symbols. As the accurate CFO is unknown in real transmission, we use BER to show the performance of CFO compensation.

### C. Implementation Details

The implementation incorporates several optimizations specifically beneficial for IoT applications where computational efficiency, energy conservation, and robustness are paramount considerations:

- **Initialization:** Convolutional weights follow He normal initialization with fan-out mode to ensure stable gradient propagation across diverse hardware patterns encountered in IoT ecosystems, while biases are initialized to $0.1$ to prevent dead neurons in early training stages. It's crucial for efficient learning on resource-limited edge devices.
- **Regularization:** Varied dropout rates ($0.25$–$0.4$) are applied across network layers to prevent co-adaptation to simulated distortion patterns and enhance generalization to unseen IoT device characteristics, with higher dropout in deeper layers to mitigate overfitting to specific hardware fingerprints in large-scale deployments.
- **Activation:** GELU activation in early layers enhances gradient flow and training stability under limited-data conditions common in IoT, while GELU/SiLU in the final FC layer helps suppress phase wrapping artifacts that can degrade frequency offset estimation accuracy in low-cost receivers operating at low SNR typical of urban IoT environments.

## IV. Performance Benchmarks

To comprehensively evaluate the proposed DNN-based frequency offset estimation algorithm, we conducted extensive simulations under varying SNR conditions representative of real-world deployments. The training dataset encompassed SNR levels ranging from $0\text{ dB}$ to $30\text{ dB}$, covering challenging conditions encountered by resource-constrained communication devices at network edge. For performance validation, specifically generated test sets at $0, 3, 6, 9,$ and $12\text{ dB}$ SNR levels were used, simulating typical communication environments from industrial settings to smart city applications.

In addition, in order to comprehensively evaluate the robustness of the proposed method, we adopted the representative channel models [27] shown in Table III.

**Table III: Channel Parameters for Implementation Scenarios in Performance Benchmarks**

| Scenario | RMS Delay Spread | Doppler Spread | Shadowing Std (dB) |
| :--- | :---: | :---: | :---: |
| **Industrial IoT** | $0.5\text{–}1\ \mu\text{s}$ | $\le 3\text{ km/h}$ | $8$ |
| **Urban Micro (UMi)** | $0.2\text{–}0.4\ \mu\text{s}$ | $\le 30\text{ km/h}$ | $4$ |
| **Indoor Office** | $\sim 0.1\ \mu\text{s}$ | $\le 3\text{ km/h}$ | $4$ |

The comparative analysis in Fig. 2 reveals fundamental distinctions in algorithmic robustness critical for reliable OFDM communications. The boxplots demonstrate superior error concentration of our method, particularly in low-SNR conditions prevalent in IoT networks with constrained transmit power. The proposed DNN estimator demonstrates remarkable consistency across all simulated SNR conditions, maintaining tightly clustered error distributions that contrast sharply with the erratic performance patterns of conventional CP-based estimation. This stability is especially valuable for IoT applications requiring consistent quality of service.

![Fig. 2: Comparison of estimation error distributions between conventional CP-based method and proposed Sim2Real framework across different SNR levels relevant to practical deployments.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig2.png)

*Fig. 2. Comparison of estimation error distributions between conventional CP-based method and proposed Sim2Real framework across different SNR levels relevant to practical deployments.*

Notably in low-SNR cases typical of deep-indoor deployments, the neural network approach exhibits inherent noise immunity, preserving stable error characteristics while the traditional CP-based method suffers severe performance degradation manifested through outlier proliferation and quartile expansion. This performance decline becomes more pronounced as the SNR decreases, ultimately leading to complete operational failure of the CP-based technique in sub-$6\text{ dB}$ environments where some communication devices operate. The interquartile range analysis further confirms the DNN's superior estimation stability, showing consistently compact error distributions that translate to reliable performance in real-world applications.

To quantify estimator consistency for OFDM system design, we calculate the error variance and compare with the Cramér-Rao Lower Bound (CRLB) [28]. This theoretical bound characterizes the minimum achievable variance for any unbiased estimator through the Fisher information matrix:

$$\mathrm{CRLB} = \frac{1}{(2\pi)^2 \cdot \mathrm{SNR} \cdot \sum_{n=0}^{N-1} n^2 |x[n]|^2}. \tag{21}$$

The CRLB's inverse proportionality to SNR ($\mathrm{CRLB} \propto \frac{1}{\mathrm{SNR}}$) establishes two fundamental principles relevant to OFDM system design:

- Theoretical optimality limit for linear unbiased estimators under ideal conditions,
- Exponential sensitivity to observation length $N$, highlighting the challenge for short-packet communications common in IoT.

**Table IV: Performance Comparison: Estimation Variance vs. CRLB ($\text{Hz}^2$)**

| SNR (dB) | DNN | CP-based | CRLB |
| :---: | :---: | :---: | :---: |
| 0 | 5455.0 | 154897.1 | 68.5 |
| 3 | 833.5 | 141586.4 | 35.3 |
| 6 | 97.8 | 119271.8 | 17.2 |
| 9 | 1669.7 | 96231.0 | 8.8 |
| 12 | 4610.7 | 67862.2 | 4.4 |

The experimental results in Table IV demonstrate that the DNN-based estimation method closely approaches the theoretical CRLB at $6\text{ dB}$ SNR, a particularly significant achievement given the challenging conditions faced by many IoT devices. More importantly, while exhibiting minor performance fluctuations in higher SNR cases ($9\text{–}12\text{ dB}$), the proposed approach maintains substantial performance enhancement over conventional CP-based methods across all tested conditions. Since the DNN-based estimator is nonlinear and biased under model mismatch, in the high-SNR regime its variance is dominated by residual approximation errors rather than noise, leading to a small error floor and minor non-monotonic fluctuations that do not affect the overall conclusions. Additionally, an increase in estimation variance from $97.8\text{ Hz}^2$ to $4610.7\text{ Hz}^2$ corresponds to an increase in the standard deviation of the estimation error from approximately $10\text{ Hz}$ to $70\text{ Hz}$, which remains negligible for modern communication systems with a subcarrier spacing on the order of $15\text{ kHz}$ (e.g., LTE, 5G, NB-IoT).

Additionally, compared with CAD-based CFO estimation, our framework demonstrates low computational complexity as shown in Table V. Since [5] mainly specifies the processing pipeline but does not provide a complete set of hyperparameters, we had to reasonably instantiate the CNN and attention modules for a fair and functional implementation under our OFDM configuration. The specific configuration of the CAD model is provided in Appendix. These results show that, under comparable BER and only slightly lower estimation variance, the CAD model requires more than an order of magnitude higher computational complexity, whereas our proposed architecture is much more lightweight and is designed to rely on device-specific fine-tuning instead of heavy attention mechanisms.

**Table V: Proposed Framework vs. CAD-Based CFO Estimation**

| Methods | Avg. BER | Avg. Var. ($\text{Hz}^2$) | Complexity (MACs) |
| :--- | :---: | :---: | :---: |
| **Proposed framework** | $2.0 \times 10^{-3}$ | $4127$ | $\approx 1.0 \times 10^6$ |
| **CAD** | $2.0 \times 10^{-3}$ | $2989$ | $\approx 1.5 \times 10^7$ |

These results validate that the data-driven approach successfully overcomes the limitations of CP-based estimation, particularly in challenging low-SNR scenarios common in large-scale IoT deployments. The demonstrated robustness makes the proposed method particularly suitable for reliable communication in heterogeneous OFDM networks with varying hardware capabilities and environmental conditions.

## V. Theoretical Analysis

This section provides a rigorous theoretical foundation for the proposed Sim2Real frequency offset estimation framework, which explains the model's ability to work on real-world cases with little fine-tuning. The analysis bridges statistical signal processing theory and modern transfer learning principles.

### A. Statistical Limits of Neural Frequency Offset Estimation

To establish a statistical performance benchmark, we first derive the CRLB for neural frequency offset estimation. Consider the received OFDM signal model with combined hardware impairments:

$$r[n] = e^{j 2\pi \theta_{\mathrm{total}} n / N} \cdot (x[n] * h[n]) + w[n] + \xi_{\mathrm{hw}}[n], \tag{22}$$

where $\theta_{\mathrm{total}} = \theta + \theta_{\mathrm{SFO}}$ represents the composite frequency offset, $h[n]$ denotes the multipath channel impulse response, $w[n] \sim \mathcal{CN}(0, \sigma_w^2)$ is complex Gaussian noise, and $\xi_{\mathrm{hw}}[n]$ captures residual hardware distortions unmodeled in simulation.

Let $\mathbf{\Phi} = [\phi_0, \phi_1, \dots, \phi_{G-1}]^T$ be the phase sequence extracted via conjugate multiplication of CP segments. For the $i$-th sample:

$$\phi_i = \arg\left( r_c[i] \cdot r_t^*[i] \right) \tag{23}$$

$$= \frac{2\pi \theta_{\mathrm{total}} i}{N} + \underbrace{\eta_{\mathrm{ch}}[i]}_{\text{channel}} + \underbrace{\eta_{\mathrm{noise}}[i]}_{\text{noise}} + \underbrace{\eta_{\mathrm{hw}}[i]}_{\text{hardware}} + 2\pi k_i, \tag{24}$$

where $k_i \in \mathbb{Z}$ accounts for phase wrapping, and $N$ represents the FFT size. The noise term $\eta_{\mathrm{noise}}[i]$ follows a wrapped Gaussian distribution $\mathcal{WN}(0, \sigma_\eta^2)$.

The Fisher Information Matrix $\mathcal{I}(\theta)$ measures the amount of information that an observable random variable carries about an unknown parameter $\theta$, and its inverse provides CRLB [29]. The Fisher information matrix for estimating $\theta$ from $\mathbf{\Phi}$ under ideal conditions is:

$$\mathcal{I}(\theta) = \mathbb{E}\left[ \left( \frac{\partial \ln p(\mathbf{\Phi}; \theta)}{\partial \theta} \right)^2 \right] = (2\pi)^2 \sum_{i=0}^{G-1} \frac{i^2}{\sigma_\eta^2}. \tag{25}$$

Thus, the Cramér-Rao lower bound (CRLB) for any unbiased estimator $\hat{\theta}$ is:

$$\mathrm{Var}(\hat{\theta}) \ge \mathcal{I}^{-1}(\theta) = \left[ (2\pi)^2 \sum_{i=0}^{G-1} \frac{i^2}{\sigma_\eta^2} \right]^{-1}. \tag{26}$$

Our neural estimator $\hat{\theta}_{\mathrm{NN}} = \mathcal{F}_{\Theta}(\mathbf{\Phi})$ achieves near-CRLB performance by learning to suppress the impairment terms $\eta_{\mathrm{ch}}, \eta_{\mathrm{hw}},$ and phase wrapping artifacts through its hierarchical architecture.

### B. Architectural Stability and Lipschitz Continuity

Additionally, to theoretically explain the model's stability under noisy conditions, we analyze the Lipschitz continuity [30] of the proposed DNN architecture. The Lipschitz constant $L$ of a function $f$ quantifies its maximum rate of change, satisfying $|f(x) - f(y)| \le L \cdot |x - y|$, which is crucial for analyzing the stability and generalization of neural networks [31]. Let the network $\mathcal{F}_{\Theta}$ be decomposed as:

$$\mathcal{F}_{\Theta} = h \circ F, \tag{27}$$

$$\text{where } F: \mathbb{R}^G \to \mathbb{R}^d \quad (\text{convolutional encoder}), \tag{28}$$

$$h: \mathbb{R}^d \to \mathbb{R} \quad (\text{regression head}). \tag{29}$$

As each layer employs activation functions with bounded derivatives (e.g., GELU with $|\mathrm{GELU}'(x)| \le 1.084$ [32]), we can bound the global Lipschitz constant $L_{\mathcal{F}}$ as:

$$\begin{aligned}
L_{\mathcal{F}} &\le \prod_{l=1}^{L} \|\mathbf{W}^{(l)}\|_2 \cdot L_\sigma^{(l)} \\
&\le \left( \prod_{l=1}^{L_{\mathrm{conv}}} \|\mathbf{W}_{\mathrm{conv}}^{(l)}\|_2 \right) \left( \prod_{l=1}^{L_{\mathrm{FC}}} \|\mathbf{W}_{\mathrm{FC}}^{(l)}\|_2 \right) \cdot (1.084)^{L_{\mathrm{conv}} + L_{\mathrm{FC}}},
\end{aligned} \tag{30}$$

where $L_\sigma^{(l)}$ denotes the Lipschitz constant of the activation function in the $l$-th layer of the network [33].

During training, weight regularization ensures $\|\mathbf{W}^{(l)}\|_2 \le \lambda^{(l)}$, yielding $L_{\mathcal{F}} \le C$, a finite constant. Consequently, input perturbations $\Delta \mathbf{\Phi}$ produce bounded output variations:

$$|\mathcal{F}_{\Theta}(\mathbf{\Phi} + \Delta \mathbf{\Phi}) - \mathcal{F}_{\Theta}(\mathbf{\Phi})| \le C \|\Delta \mathbf{\Phi}\|_2. \tag{31}$$

This stability property explains the network's noise resilience observed in low-SNR cases.

### C. Domain Adaptation With Limited Real Data

Finally, we explain that the proposed two-stage framework can be adapted to the real-world RF devices' impairments according to theoretical analysis and Principal Component Analysis (PCA) [34]. Although the simulation domain $\mathcal{P}_{\mathrm{sim}}$ and the real domain $\mathcal{P}_{\mathrm{real}}$ differ due to unmodeled hardware distortions, the shift between them is constrained and low-dimensional, making adaptation with limited real data feasible.

![Fig. 3: PCA of High-Dimensional Features in 3 datasets.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig3.png)

*Fig. 3. PCA of High-Dimensional Features in 3 datasets.*

In practical SDR platforms, impairments such as I/Q imbalance, phase noise, and sampling-clock drift originate from a finite set of non-ideal analog components (e.g., oscillators, mixers, amplifiers). Each impairment type can be described by a small number of physical parameters; for instance, I/Q imbalance is often characterized by gain and phase mismatch, while oscillator drift corresponds to a single frequency offset. Consequently, the overall hardware distortion does not span the entire high-dimensional signal space. Instead, all possible impaired signals for a given device class lie on or near a low-dimensional manifold $\mathcal{M}$ embedded in the ambient feature space, with intrinsic dimension $d \ll G$, where $G$ is the length of the extracted phase sequence.

This low-dimensional structure implies that the domain shift between simulation and reality is not arbitrary but resides within a bounded subspace. Therefore, although the feature distributions $\mathcal{P}_{\mathrm{sim}}$ and $\mathcal{P}_{\mathrm{real}}$ differ, their discrepancy can be corrected efficiently by adjusting only a small subset of the model parameters. Specifically, we can fine-tune with the final regression layers. Freezing the convolutional frontend preserves the general feature representations learned from diverse simulated impairments, while fine-tuning the regression head aligns the output mapping with the device-specific distortion manifold $\mathcal{M}$.

This theoretical premise is supported by an empirical analysis of the feature distributions. We performed PCA on the high-dimensional features extracted by the CNN from three datasets: the simulation dataset, and real-world datasets collected using a USRP N210 and a HackRF One with a USRP B210 serving as a transmitter. We project these features onto their first three principal components and the result is shown in Fig. 3. We can observe a significant overlap in the core clusters of the three distributions, with the HackRF One data exhibiting a higher degree of dispersion around the main cluster. This visualization corroborates the claim that the underlying feature manifolds for different hardware platforms are closely aligned in a low-dimensional subspace, even though device-specific imperfections introduce bounded variations.

The adaptation efficiency is further enhanced by the fact that the real-world impairment manifold is smooth and locally linearizable with respect to the network's feature representation. Let the feature extractor $F: \mathbb{R}^G \to \mathbb{R}^d$ map the input phase sequence to a $d$-dimensional embedding. For a target device, the real-domain features concentrate around a shifted mean $\mu_{\mathrm{real}}$ with covariance $\Sigma_{\mathrm{real}}$, both of which are close to their simulated counterparts under the manifold assumption. Fine-tuning the regression head $h$ effectively learns a linear correction $\Delta h$ such that:

$$h_{\mathrm{adapted}}(z) = h_{\mathrm{pre}}(z) + \Delta h(z), \quad z = F(\mathbf{\Phi}), \tag{32}$$

where $\Delta h$ compensates for the residual bias induced by the device-specific shift. Since the required correction is small and structured, a limited set of real samples (e.g., $m = 1,000$ frames) provides sufficient information to estimate $\Delta h$ robustly, without overfitting.

Thus, the proposed approach leverages the low-dimensional geometry of hardware impairments to achieve data-efficient adaptation. By pre-training on a rich set of simulated distortions and fine-tuning only the final layers on a small real dataset, the model rapidly adapts to new devices while maintaining generalization across heterogeneous hardware. It's a key requirement for scalable deployments.

## VI. Fine-Tuning and Evaluation

### A. Device-Specific Fine-Tuning Protocol

The transfer learning framework was validated through cross-device calibration on three commercially available SDR platforms representing different cost and performance tiers relevant to IoT deployments: USRP B210 (mid-range), USRP N210 with UBX40 daughterboard (high-performance), and HackRF One (low-cost). As illustrated in Fig. 5, these Commercial Off-The-Shelf (COTS) SDR devices manifest varying levels of CFO during practical experimentation, attributable to inherent hardware limitations including local oscillator instability and constrained frequency division capabilities typical of IoT-grade hardware.

It's noteworthy that the local oscillator (LO) accuracy of the hardware also introduces certain SFO. Taking the USRP N210 as an example, according to the datasheet the local oscillator accuracy is specified at $2.5\text{ ppm}$ with an ADC sample rate of $100\text{ MHz}$. It makes USRP fail to reach the target sampling frequency. In addition, the target sampling rate also deviates from the system-specified sampling rate because it is derived from the main clock division.

To establish the fine-tuning dataset, each device collected real OFDM frames under its deployment conditions. The experimental configuration is summarized in Table VI, with parameters selected to balance the spectral efficiency and processing requirements appropriate for resource-constrained edge communication nodes.

**Table VI: Configuration of Transmitted OFDM Frame for IoT-Oriented Evaluation**

| Parameter | Value |
| :--- | :---: |
| Sample Rate (Hz) | $1.92 \times 10^6$ |
| Symbol Length | $128$ |
| CP Length | $32$ |
| Number of Symbols | $10$ |
| Modulation | DQPSK |

![Fig. 4: DQPSK transmission scheme for robust demodulation in phase-ambiguous IoT channels.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig4.png)

*Fig. 4. DQPSK transmission scheme for robust demodulation in phase-ambiguous IoT channels.*

![Fig. 5: Heterogeneous SDR platforms used for fine-tuning and evaluation, representing different IoT device classes.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig5.png)

*Fig. 5. Heterogeneous SDR platforms used for fine-tuning and evaluation, representing different IoT device classes.*

The absence of pilot sequences in our OFDM configuration designed for spectral efficiency makes it unable for the system to perform conventional channel estimation, inevitably introducing phase rotation artifacts at the receiver. To circumvent this impairment while maintaining compatibility with low-complexity receivers, we implement Differential Quadrature Phase-Shift Keying (DQPSK) modulation across subcarriers, leveraging its self-referential phase encoding to eliminate coherent detection dependencies. As illustrated in Fig. 4, the operational principle of DQPSK resolves the inherent demodulation challenges under phase-ambiguous channels common in low-cost IoT hardware. For the DQPSK system, each symbol's phase $\phi_k$ is determined by:

$$\phi_k = (\phi_{k-1} + \Delta \phi_k) \bmod 2\pi, \tag{33}$$

where $\Delta \phi_k \in \left\{ 0, \frac{\pi}{2}, \pi, \frac{3\pi}{2} \right\}$ carries $2$ bits per symbol [35]. In this configuration, the transmission of $1,000$ OFDM frames required for device-specific fine-tuning achieves a total time of $834\text{ ms}$, demonstrating the practical feasibility for OFDM receivers calibration with minimal overhead.

To further investigate the impact of fine-tuning data size, we conducted an ablation study using $500$, $1,000$, and $2,000$ real OFDM frames per device. As shown in Fig. 6, using $500$ frames already yields a noticeable improvement over the purely pre-trained model, while increasing from $1,000$ to $2,000$ frames brings only marginal gains. These results empirically justify our choice of $1,000$ frames as a cost-effective operating point for device-specific calibration.

![Fig. 6: The BER performance of DNN with different numbers of fine-tuning frames.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig6.png)

*Fig. 6. The BER performance of DNN with different numbers of fine-tuning frames.*

We use $1,000$ OFDM frame symbols generated by modulating random bit sequences and collected with SDR transceivers. This approach is particularly important for resource-constrained IoT applications, where training data is often limited. This approach ensures statistical independence and diversity of training samples while obeying protocol with standard wireless communication frameworks used in OFDM-based systems.

Although fine-tuning was benchmarked on an NVIDIA GeForce RTX 4060 Mobile in this work, the operation targets only the regression head ($\sim 164\text{K}$ parameters, $5\text{–}7\%$ of total network). Based on the $5 \times 10^9$ MACs required for fine-tuning $1,000$ frames and the theoretical peak throughput of a Raspberry Pi 4 ($\sim 13.5\text{ GFLOPS}$), the fine-tuning is estimated to complete within $1$ second, confirming feasibility on commodity single-board computers commonly used as IoT edge gateways. Considering the entire pipeline, including signal reception, synchronization, pre-trained parameter loading, OFDM frame feature extraction, forward propagation through the frozen backbone, regression-head training, and backpropagation, the total fine-tuning time on a Raspberry Pi 4 is estimated to be under $9$ seconds. For scenarios with even stricter resource constraints, on-device adaptation with quantized models (e.g., INT8 via TensorFlow Lite) can further reduce both memory footprint and inference latency, which we identify as a promising direction for future work.

To assess the feasibility of the receiver-centric architecture for practical deployments where receivers must interoperate with diverse transmitters, three SDR devices were configured as receivers while two distinct SDR platforms served as transmitters to emit the $1,000$ OFDM frames for system calibration. This configuration validates the approach's suitability for heterogeneous networks containing mixed hardware types.

### B. Experimental Results

Since the ground-truth frequency offset is unobservable in practical SDR transmission scenarios in our experiment, we evaluated estimation accuracy indirectly by compensating the received signal with the estimated frequency offset and analyzing the demodulation results. The constellation diagrams of demodulated symbols are shown in Fig. 7, providing visual assessment of frequency offset correction effectiveness across different hardware platforms.

![Fig. 7: Demodulation results after frequency offset compensation across heterogeneous SDR platforms, demonstrating the effectiveness of the proposed approach for IoT device calibration.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig7.png)

*Fig. 7. Demodulation results after frequency offset compensation across heterogeneous SDR platforms, demonstrating the effectiveness of the proposed approach for IoT device calibration.*

The absence of pilot sequences within OFDM frames induces cumulative phase rotation across received symbols. The comparative analysis reveals that while the pre-trained model demonstrates suboptimal performance when directly applied to real-world SDR-received signals, the fine-tuned version (adapted through only $1,000$ OFDM frames) achieves significantly enhanced frequency offset estimation accuracy suitable for resource-constrained devices. As quantified in Fig. 7, the refined model outperforms conventional CP-based estimation algorithms under indoor multipath conditions representative of typical IoT operating environments.

Since DQPSK modulation encodes information in the phase rather than amplitude of each symbol, we performed power normalization for each symbol to ensure fair comparison. Experimental results reveal significant difference in frequency offset estimation accuracy across heterogeneous SDR platforms, highlighting the importance of device-specific adaptation for practical deployments. For high-stability clock architectures exemplified by the USRP N210, conventional CP-based estimation approximately achieves reliable demodulation. In contrast, cost-constrained SDRs like the HackRF One, a representative of low-cost IoT hardware, require domain-adapted neural models through fine-tuning to effectively compensate frequency offset. Notably, pre-trained models demonstrate hardware-independent generalization capabilities when applied to USRP B210/N210 platforms without fine-tuning, suggesting their suitability for higher-grade IoT equipment.

To systematically evaluate frequency offset correction performance, we conducted a comparative bit error rate (BER) analysis across multiple frequency offset estimation algorithms under standardized channel conditions. The results are shown in Fig. 8. Experimental results demonstrate that per-device model fine-tuning universally enhances frequency offset estimation accuracy across all three SDR platforms, with particular significance for heterogeneous IoT networks containing mixed hardware types. Notably, the HackRF One exhibits the most substantial performance gain, where domain-adapted neural estimators reduce BER by approximately $48\%$ (to $1/30$ of CP-based levels) compared to non-adapted configurations, demonstrating the particular value of our approach for low-end devices with significant hardware impairments.

![Fig. 8: BER analysis across multiple CFO estimation algorithms under IoT-relevant channel conditions.](assets/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_fig8.png)

*Fig. 8. BER analysis across multiple CFO estimation algorithms under IoT-relevant channel conditions.*

## VII. Conclusion and Future Work

This paper introduces a practical Sim2Real transfer learning framework for device-specific frequency offset calibration in OFDM systems, addressing the challenge of hardware heterogeneity across software-defined radio platforms. The framework combines hardware-aware simulation pre-training with a lightweight, receiver-centric fine-tuning strategy, enabling robust and efficient adaptation to diverse devices with minimal real-world data.

The primary contributions are summarized as:

- A lightweight device adaptation mechanism that enables efficient per-device calibration with minimal computational overhead.
- A receiver-centric adaptation strategy requiring only $1,000$ real OFDM frames per device, eliminating the need for pairwise transceiver calibration.
- A noise-resistant hybrid neural architecture that achieves a $48\%$ BER improvement over conventional CP-based methods in realistic multipath conditions.

Experimental validation across USRP B210, N210, and HackRF One platforms confirms the framework's effectiveness, particularly for low-cost SDRs with inherent oscillator instability. The approach successfully bridges the simulation-to-reality gap, providing reliable frequency offset calibration suitable for scalable IoT deployments.

Future research will extend this work to joint CFO-channel estimation, investigate federated calibration strategies to further reduce data requirements, and explore integration with emerging IoT communication standards for massive machine-type communications.

## Appendix: Model Configuration for the CAD Baseline

- **Two CNN branches (for $\mathbf{Y}_1$ and $\mathbf{Y}_2$):**
  - Input length: $320$ (1D sequence).
  - Channels: $C_{\mathrm{in}} = 1$ for $\mathbf{Y}_1$, $C_{\mathrm{in}} = 2$ for $\mathbf{Y}_2$.
  - First conv: kernel size $5$, `out_channels` $32$, padding to keep length $320$.
  - Residual stack: $3$ residual blocks, each with $2$ conv layers (kernel size $5$, `in_channels` $32$, `out_channels` $32$, same padding).
  - Temporal max-pooling with stride $2$ after the residual stack, output size per branch: $160 \times 32$.
- **Feature fusion and attention:**
  - Concatenate the two branches: feature map $160 \times 64$.
  - Flatten to a vector of length $L = 160 \times 64 = 10,240$.
  - Attention layer implemented as a fully connected layer with $\tanh$ and $\mathrm{softmax}$, mapping $L \to L' = 512$.
- **Final DNN:**
  - Three hidden layers: $512 \to 256 \to 128 \to 64$ with non-linear activations.
  - Output layer: $64 \to 1$ for CFO regression.

## References

1. J. Zheng, Z. Shi, S. He, and C. Gu, "Sim2Real deep transfer for per-device CFO calibration," in *Proc. IEEE Global Commun. Conf.*, Dec. 2025, pp. 5574–5579.
2. A. Laya, L. Alonso, and J. Alonso-Zarate, "Is the random access channel of LTE and LTE—A suitable for M2M communications? A survey of alternatives," *IEEE Commun. Surveys Tuts.*, vol. 16, no. 1, pp. 4–16, 1st Quart., 2014.
3. R. S. Sinha, Y. Wei, and S.-H. Hwang, "A survey on LPWA technology: LoRa and NB-IoT," *ICT Exp.*, vol. 3, no. 1, pp. 14–21, Mar. 2017.
4. S. J. Maeng, O. Ozdemir, I. Guvenç, M. L. Sichitiu, R. Dutta, and M. Mushi, "AERIQ: SDR-based LTE I/Q measurement and analysis framework for air-to-ground propagation modeling," in *Proc. IEEE Aerosp. Conf.*, Mar. 2023, pp. 1–11.
5. M. S. Chaudhari, S. Majhi, and S. Jain, "CNN-attention-DNN design for CFO estimation of non-pilot-assisted OFDM system," *IEEE Commun. Lett.*, vol. 27, no. 2, pp. 551–555, Feb. 2023.
6. X. Wei, L. Zhang, W. Yuan, F. Liu, S. Li, and Z. Wei, "SDR system design and implementation on delay-Doppler communications and sensing," in *Proc. IEEE Wireless Commun. Netw. Conf. (WCNC)*, Mar. 2023, pp. 1–6.
7. J. Zheng, Z. Shi, X. Guo, S. He, C. Gu, and J. Chen, "A tutorial on SDR-based NB-IoT PHY: Synchronization, demodulation, and validation," *IEEE Commun. Surveys Tuts.*, vol. 28, pp. 4458–4484, 2026.
8. Y. Yao and G. B. Giannakis, "Blind carrier frequency offset estimation in SISO, MIMO, and multiuser OFDM systems," *IEEE Trans. Commun.*, vol. 53, no. 1, pp. 173–183, Jan. 2005.
9. E. Y. Imana, T. Yang, and J. H. Reed, "Suppressing the effects of aliasing and IQ imbalance on multiband spectrum sensing," *IEEE Trans. Veh. Technol.*, vol. 66, no. 2, pp. 1074–1086, Feb. 2017.
10. J. A. Barnes, "The measurement of linear frequency drift in oscillators," in *Proc. 15th Annu. Precise Time Time Interval Syst. Appl. Meeting*, 1983, pp. 551–582.
11. J. Zheng et al., "SoftNB: A fully functional NB-IoT PHY for various SDR platforms," in *Proc. IEEE 32nd Int. Conf. Netw. Protocols (ICNP)*, Oct. 2024, pp. 1–11.
12. J. Zheng et al., "SoftNB: Design and implementation of an NB-IoT PHY software-defined radio," *IEEE Trans. Netw.*, vol. 34, pp. 3792–3807, 2026.
13. T. Fusco and M. Tanda, "ML-based symbol timing and frequency offset estimation for OFDM systems with noncircular transmissions," *IEEE Trans. Signal Process.*, vol. 54, no. 9, pp. 3527–3541, Sep. 2006.
14. K. Nikitopoulos and A. Polydoros, "Compensation schemes for phase noise and residual frequency offset in OFDM systems," in *Proc. IEEE Global Telecommun. Conf.*, Nov. 2001, pp. 330–333.
15. S. Singh, S. Kumar, S. Majhi, U. Satija, and C. Yuen, "Blind carrier frequency offset estimation techniques for next-generation multicarrier communication systems: Challenges, comparative analysis, and future prospects," *IEEE Commun. Surveys Tuts.*, vol. 27, no. 1, pp. 1–36, Feb. 2025.
16. H.-G. Jeon, K.-S. Kim, and E. Serpedin, "An efficient blind deterministic frequency offset estimator for OFDM systems," *IEEE Trans. Commun.*, vol. 59, no. 4, pp. 1133–1141, Apr. 2011.
17. T.-C. Lin and S.-M. Phoong, "A new cyclic-prefix based algorithm for blind CFO estimation in OFDM systems," *IEEE Trans. Wireless Commun.*, vol. 15, no. 6, pp. 3995–4008, Jun. 2016.
18. T. Roman, S. Visuri, and V. Koivunen, "Blind frequency synchronization in OFDM via diagonality criterion," *IEEE Trans. Signal Process.*, vol. 54, no. 8, pp. 3125–3135, Aug. 2006.
19. A. Albehadili, O. Hussein, M. Sarkhi, V. K. Devabhaktuni, J. Kim, and A. Y. Javaid, "Machine learning-based PHY-authentication for mobile OFDM transceivers," in *Proc. IEEE 92nd Veh. Technol. Conf. (VTC-Fall)*, Nov. 2020, pp. 1–6.
20. M. M. E. Kotb, M. R. A.-H. Mohamed, A. Y. H. A. Fahmy, and A. S. S. S. Mohra, "Fine carrier frequency offset estimation for OFDM and MIMO-OFDM systems: A comparative study," *Sci. Rep.*, vol. 15, no. 1, May 2025. [Online]. Available: https://www.nature.com/articles/s41598-025-98233-3
21. S. Kumari, K. K. Srinivas, and P. Kumar, "Channel and carrier frequency offset equalization for OFDM based UAV communications using deep learning," *IEEE Commun. Lett.*, vol. 25, no. 3, pp. 850–853, Mar. 2021.
22. R. M. Dreifuerst, R. W. Heath, M. N. Kulkarni, and J. Charlie, "Deep learning-based carrier frequency offset estimation with one-bit ADCs," in *Proc. IEEE 21st Int. Workshop Signal Process. Adv. Wireless Commun. (SPAWC)*, May 2020, pp. 1–5.
23. Y. Wu, G. D. Singh, M. Beikmirza, L. C. N. de Vreede, M. Alavi, and C. Gao, "OpenDPD: An open-source end-to-end learning & benchmarking framework for wideband power amplifier modeling and digital pre-distortion," in *Proc. IEEE Int. Symp. Circuits Syst. (ISCAS)*, May 2024, pp. 1–5.
24. S. Anand, P. Paritosh, and P. Kumar, "Hyperparameter optimized DNN for OFDM signal detection in the presence of CFO and PO," in *Proc. Int. Conf. Microw., Opt., Commun. Eng. (ICMOCE)*, May 2023, pp. 1–4.
25. T. Deepa, A. Prakash, M. S. Jenifer, and A. Varma, "Enhancing modulation scheme with efficient decomposition algorithm for future SDR-based communication systems," in *Proc. 1st Int. Conf. Innov. Commun., Electr. Comput. Eng. (ICICEC)*, Oct. 2024, pp. 1–4.
26. P. H. Moose, "A technique for orthogonal frequency division multiplexing frequency offset correction," *IEEE Trans. Commun.*, vol. 42, no. 10, pp. 2908–2914, Oct. 1994.
27. *Study on Channel Model for Frequencies From 0.5 to 100 GHz*, document TR 38.901, 2018.
28. F. Bellili, A. Methenni, and S. Affes, "Closed-form CRLBs for CFO and phase estimation from turbo-coded square-QAM-modulated transmissions," *IEEE Trans. Wireless Commun.*, vol. 14, no. 5, pp. 2513–2531, May 2015.
29. S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*. Upper Saddle River, NJ, USA: Prentice-Hall, 1993.
30. W. W. Hager, "Lipschitz continuity for constrained processes," *SIAM J. Control Optim.*, vol. 17, no. 3, pp. 321–338, May 1979.
31. A. Virmaux and K. Scaman, "Lipschitz regularity of deep neural networks: Analysis and efficient estimation," in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 31, 2018, pp. 3839–3848.
32. M. Lee, "Mathematical analysis and performance evaluation of the GELU activation function in deep learning," *J. Math.*, vol. 2023, pp. 1–13, Aug. 2023.
33. T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida, "Spectral normalization for generative adversarial networks," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018. [Online]. Available: https://www.semanticscholar.org/paper/Spectral-Normalization-for-Generative-Adversarial-Miyato-Kataoka/84de7d27e2f6160f634a483e8548c499a2cda7fa
34. H. Abdi and L. J. Williams, "Principal component analysis," *Wiley Interdiscipl. Reviews, Comput. Statist.*, vol. 2, no. 4, pp. 433–459, 2010.
35. Q. Chang, Y. Tian, J. Gao, T. Ye, Q. Li, and Y. Su, "Generation and transmission of optical carrier suppressed-optical differential (quadrature) phase-shift keying (OCS-OD(Q)PSK) signals in radio over fiber systems," *J. Lightw. Technol.*, vol. 26, no. 15, pp. 2611–2618, Aug. 31, 2008.

## Biographies

- **Chaojie Gu** (Senior Member, IEEE) received the B.Eng. degree in information security from Harbin Institute of Technology, Weihai, China, in 2016, and the Ph.D. degree in computer science and engineering from Nanyang Technological University, Singapore, in 2020. He was a Research Fellow with Singtel Cognitive and Artificial Intelligence Laboratory for Enterprise in 2021. He is currently an Assistant Professor with the College of Control Science and Engineering, Zhejiang University, Hangzhou, China. His research interests include the IoT, the Industrial IoT, edge computing, and low-power wide area networks.
- **Jingze Zheng** (Graduate Student Member, IEEE) received the B.E. degree from Zhejiang University in 2023. He is currently pursuing the Ph.D. degree with the College of Information Science and Electronic Engineering, Zhejiang University. His research interests include the Internet of Things and AI-assisted wireless communication.
- **Haoran Shi** (Graduate Student Member, IEEE) received the B.Eng. degree from Harbin Engineering University, China, in 2022. He is currently pursuing the Ph.D. degree with the College of Control Science and Engineering, Zhejiang University, China. His research interests include the Internet of Things and sensing and communications. He was a recipient of the Best Paper Award in IEEE HPCC 2024.
- **Yichuan Yang** (Graduate Student Member, IEEE) received the B.Eng. degree from the College of Control Science and Engineering, Zhejiang University, Hangzhou, China, in 2025. He is currently pursuing the Ph.D. degree with the College of Control Science and Engineering, Zhejiang University. His current research interests include the Internet of Things (IoT) communications, low-power wide-area networks (LPWAN), and communications over unreliable networks.
- **Shibo He** (Senior Member, IEEE) received the Ph.D. degree in control science and engineering from Zhejiang University, Hangzhou, China, in 2012. From November 2010 to November 2011, he was a Visiting Scholar with the University of Waterloo, Waterloo, ON, Canada. From March 2014 to May 2014, he was an Associate Research Scientist and from May 2012 to February 2014, a Post-Doctoral Scholar with Arizona State University, Tempe, AZ, USA. He is currently a Professor with Zhejiang University. His research interests include the Internet of Things, crowdsensing, and big data analysis.
- **Zhiguo Shi** (Fellow, IEEE) received the B.S. and Ph.D. degrees in electronic engineering from Zhejiang University, Hangzhou, China, in 2001 and 2006, respectively. Since 2006, he has been a Faculty Member with the College of Information Science and Electronic Engineering, Zhejiang University, where he is currently a Full Professor. From 2011 to 2013, he visited the Broadband Communications Research Group, University of Waterloo, Waterloo, ON, Canada. His research interests include array signal processing, localization, and the Internet-of-Things with applications to drone surveillance.

---
*1536-1276 © 2026 IEEE. All rights reserved.*
