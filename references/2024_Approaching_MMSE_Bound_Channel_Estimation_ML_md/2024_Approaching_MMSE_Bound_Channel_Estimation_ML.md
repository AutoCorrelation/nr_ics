---
title: Approaching the MMSE Bound of Channel Estimation by Machine Learning
authors:
- Federico Penna
- Hyukjoon Kwon
- Dongwoon Bai
affiliation: Samsung Semiconductor, Inc., SoC Lab, San Diego, CA 92121, USA
year: 2024
identifier: null
source_pdf: PID2024001900 Approaching the MMSE Bound of Channel__Estimation by Machine Learning.pdf
pages: 5
ingested_at: '2026-12-17'
type: paper
status: raw
tags:
- paper
- channel-estimation
- LMMSE
- machine-learning
- 5G-NR
- OFDM
figures:
- id: fig1
  label: Fig. 1
  page: 3
  file: assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig1.png
  caption: 'Fig. 1. High-level view of a two-step LMMSE CE procedure with LCE refinement. In this example, the PRG size is 2 RBs.'
- id: fig2
  label: Fig. 2
  page: 4
  file: assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig2.png
  caption: 'Fig. 2. Detailed block diagram of the proposed LCE scheme.'
- id: fig3
  label: Fig. 3
  page: 5
  file: assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig3.png
  caption: 'Fig. 3. Example of performance of LCE with non-ideal PDP information. Top: CE NMSE; bottom: BLER.'
- id: fig4
  label: Fig. 4
  page: 5
  file: assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig4.png
  caption: 'Fig. 4. Example of performance of LCE with non-ideal LMMSE input size. Top: CE NMSE; bottom: BLER.'
---

# Approaching the MMSE Bound of Channel Estimation by Machine Learning

**Federico Penna, Hyukjoon Kwon, and Dongwoon Bai**  
Samsung Semiconductor, Inc., SoC Lab, San Diego, CA 92121, USA  
`{f.penna, hyukjoon.k, dongwoon.bai}@samsung.com`

## Abstract

In wireless communication systems where the received signal model is linear with Gaussian-distributed channel and noise, linear minimum mean square error (LMMSE) channel estimation (CE) achieves the best performance in terms of mean square error (MSE). However, LMMSE CE relies on parameters that may be either unavailable at the receiver (e.g., accurate knowledge of the power delay profile (PDP)) or too complex for practical implementation (e.g., the LMMSE filter size). A suboptimal choice of parameters may severely degrade LMMSE CE performance. Motivated by this observation, we investigate machine learning as a tool for refining and improving CE performance. We show that our proposed low-complexity learning-aided LMMSE CE can overcome the impact of suboptimal parameters and approach the ideal LMMSE performance.

## I. Introduction

In wireless communication systems based on orthogonal frequency division multiplexing (OFDM), such as 5G New Radio (NR), channel estimation (CE) is enabled by pilots, i.e., known sequences transmitted at predefined locations in the OFDM grid. Among pilot-based CE techniques, linear minimum mean square error (LMMSE) [1]–[3] is optimal in the mean square error (MSE) sense, as long as the received signal model is linear, and channel and noise are jointly Gaussian distributed. This includes the important case of Rayleigh fading (Jakes's model) where the channel impulse response is a Gaussian process.

The calculation of LMMSE filter coefficients requires the knowledge of a number of parameters. In particular, in the frequency domain (FD), the LMMSE filter is a function of the frequency correlation between pilot subcarriers and target subcarriers. The frequency correlation, in turn, depends on the power delay profile (PDP) of the channel. PDP information is critical to FD-LMMSE performance, but it is not always available. A common approximation when PDP information is not available is to assume uniform PDP (see Sec. III-B for more details). Another input to the FD-LMMSE filter is the signal-to-noise ratio (SNR), which needs to be estimated and is affected by estimation error. A further source of suboptimality in practical FD-LMMSE filters is the number of pilot subcarriers taken as input. Ideally, when performing CE for a given frequency interval, the filter should use all the pilots contained in that interval. However, the number of input pilots determines the size of a matrix inverse; therefore, it is desirable in practice to reduce the FD-LMMSE input size for complexity reduction.

All these non-ideal parameters (inaccurate PDP and SNR estimation, limited input size) result in performance degradation. The practical LMMSE CE performance can be quite far from the theoretical minimum MSE. In this paper, we present a low-complexity machine learning (ML) algorithm, based on a multi-layer perceptron (MLP) with a single hidden layer consisting of a limited number of nodes, which refines the output of FD-LMMSE. Our effort is to seek a hardware-friendly ML solution for CE, which can be readily implemented without requiring a dedicated hardware accelerator. We show that the proposed approach is effective in overcoming the impact of non-ideal parameters, thereby improving the performance of FD-LMMSE and approaching the optimal MSE.

The remainder of the paper is organized as follows: in Sec. II we review related prior contributions; in Sec. III we formulate the CE problem; in Sec. IV we describe our proposed learning-aided CE scheme; in Sec. V we present simulation results; and Sec. VI concludes.

## II. Prior Work

Multiple ML-based techniques for CE were introduced in the literature, including convolutional neural networks (CNN) [4], recurrent neural networks (RNN) [5], two-stage deep neural networks (DNN) [7], and residual neural networks (ResNet) [8]. The issue with these approaches is that their complexity is prohibitive for practical hardware implementation in the user equipment (UE). Our proposed solution is inspired by [9], which proposed a joint time and frequency CE architecture based on MLP; in the present work, we further reduce complexity by targeting the frequency dimension only, and we investigate the impact of non-ideal LMMSE parameters.

Another closely related contribution is [10], where ML is used to refine the output of least squares (LS) CE. The argument is that LMMSE CE is not practical because it requires knowledge of channel and noise statistics; for this reason, LS CE is taken as a baseline scheme, and its performance is improved by applying a DNN. It is claimed that this approach can outperform LMMSE CE in terms of MSE, by learning higher-order statistics; however, by definition, no estimator can outperform LMMSE CE in terms of MSE, as long as second-order noise and channel statistics are known and a linear Gaussian model is assumed. In our paper, we apply LMMSE (with non-ideal parameters) as our baseline scheme, instead of LS. This is motivated by two reasons: first, LMMSE, even with approximate parameters, typically outperforms LS especially in the low SNR regime; second, it is preferable to build a ML solution on top of (approximate) LMMSE, which is commonly available as the current state-of-the-art approach.

A theoretical analysis of ML-aided CE is presented in [11], showing that ML-based CE, asymptotically in the number of training samples, approaches MMSE performance without requiring prior knowledge of channel statistics. This theoretical finding is aligned with our results. Note, however, that [11] considers a CE framework entirely based on ML, while our work focuses on the refinement of a preliminary LMMSE estimate: in this way, we achieve near-MMSE performance with a single hidden layer, while in [11] convergence is guaranteed only with multiple hidden layers.

## III. Problem Formulation

### A. System Model

We consider CE at the UE side in a 5G NR system. The task of the receiver is to estimate the downlink channel coefficients over a subset of resource elements (REs) of interest within the OFDM resource grid. In NR, the pilot sequence used for CE is called *demodulation reference signal* (DMRS), which is transmitted by the base station (gNB) on predefined REs. The target REs for CE are the ones carrying the payload data which need to be demodulated. Fig. 1 shows one possible example of DMRS configuration, where green REs represent DMRS and white REs are potential target REs.

CE is performed over blocks of one slot (14 OFDM symbols) in the time domain and $N_{\mathrm{SC}} = 12 N_{\mathrm{RB}}$ contiguous subcarriers in the frequency domain, which form a *precoding resource block group* (PRG). Here, $N_{\mathrm{RB}}$ is the number of resource block (RBs), e.g., $N_{\mathrm{RB}} = 2$ in Fig. 1. Denote by $N_{\mathrm{P}}$ the number of pilot (DMRS) subcarriers in a PRG for a certain OFDM symbol (e.g., $N_{\mathrm{P}} = 12$ in Fig. 1), and by $\mathbf{y} \in \mathbb{C}^{N_{\mathrm{P}} \times 1}$ the received signal on the $N_{\mathrm{P}}$ pilot subcarriers.

To make our model compliant with NR specifications, but without loss of generality, we assume that DMRS for two data layers ($l \in \{0, 1\}$) may be multiplexed by a frequency domain orthogonal cover code (FD-OCC) over pairs of subcarriers [13]. After removing the known pilot sequence, the received signal $\mathbf{y}$ can be expressed as

$$\mathbf{y} = \mathbf{X}_0 \mathbf{p}_0 + \mathbf{X}_1 \mathbf{p}_1 + \mathbf{n}, \tag{1}$$

where $\mathbf{p}_l \in \mathbb{C}^{N_{\mathrm{P}} \times 1}$ is the vector of channel coefficients on the pilot subcarriers for layer $l$; diagonal matrices $\mathbf{X}_0 = \mathbf{I}_{N_{\mathrm{P}}}$ and $\mathbf{X}_1 = \mathrm{diag}_{N_{\mathrm{P}}}(1, -1, \dots, 1, -1)$ contain the FD-OCC coefficients for the two layers; and $\mathbf{n} \in \mathbb{C}^{N_{\mathrm{P}} \times 1} \sim \mathcal{CN}(\mathbf{0}, \sigma^2 \mathbf{I})$ is a vector of uncorrelated circularly symmetric complex Gaussian (CSCG) noise. Note that, if a single layer is present, the model in (1) still holds with $\mathbf{X}_1 = \mathbf{0}$.

### B. Conventional LMMSE Channel Estimation

The goal of CE is to estimate the channel vector coefficients for all the configured layers on all the $14 N_{\mathrm{SC}} = 168 N_{\mathrm{RB}}$ REs in a PRG. This can be achieved in a single step by a 2D-LMMSE filter [1] that takes as input the received signals on all the DMRS REs in the PRG, with filter coefficients accounting for both time and frequency correlation. However, this solution requires a large matrix inversion.

A more practical LMMSE estimator consists of two steps [3], as shown in Fig. 1. First, an FD-LMMSE filter is applied to obtain channel estimates $\hat{\mathbf{h}}_l^{(\mathrm{FD})} \in \mathbb{C}^{N_{\mathrm{SC}} \times 1}$ over the entire subcarrier range, for each of the OFDM symbols containing DMRS. Then, a time domain (TD)-LMMSE filter is applied to interpolate/extrapolate the FD-LMMSE output to all other REs in the PRG. Given the received signal model in (1), the FD-LMMSE estimator is expressed as

$$\begin{aligned}
\hat{\mathbf{h}}_l^{(\mathrm{FD})} &= \mathbb{E}[\mathbf{h}_l \mathbf{y}^H] \left( \mathbb{E}[\mathbf{y} \mathbf{y}^H] \right)^{-1} \mathbf{y} \\
&= \mathbf{R}_{\mathbf{h},\mathbf{p}} \mathbf{X}_l^H \left( \mathbf{X}_0 \mathbf{R}_{\mathbf{p},\mathbf{p}} \mathbf{X}_0^H + \mathbf{X}_1 \mathbf{R}_{\mathbf{p},\mathbf{p}} \mathbf{X}_1^H + \sigma^2 \mathbf{I} \right)^{-1} \mathbf{y},
\end{aligned} \tag{2}$$

where $\mathbf{R}_{\mathbf{h},\mathbf{p}} = \mathbb{E}[\mathbf{h}_0 \mathbf{p}_0^H] = \mathbb{E}[\mathbf{h}_1 \mathbf{p}_1^H] \in \mathbb{C}^{N_{\mathrm{SC}} \times N_{\mathrm{P}}}$ is a matrix of frequency correlations between each channel subcarrier and each pilot subcarrier, and $\mathbf{R}_{\mathbf{p},\mathbf{p}} = \mathbb{E}[\mathbf{p}_0 \mathbf{p}_0^H] = \mathbb{E}[\mathbf{p}_1 \mathbf{p}_1^H] \in \mathbb{C}^{N_{\mathrm{P}} \times N_{\mathrm{P}}}$ is a matrix of frequency correlations between each pair of pilot subcarriers.

The filter in (2) is optimal in the minimum mean square error (MMSE) sense, as long as the channel and noise are jointly Gaussian and all the parameters $\mathbf{R}_{\mathbf{h},\mathbf{p}}, \mathbf{R}_{\mathbf{p},\mathbf{p}}, \sigma^2$ are known. As mentioned in Sec. I, this is usually not the case in reality. The noise power $\sigma^2$ is estimated, e.g., from the DMRS received signal itself [12] and is subject to estimation error. Matrices $\mathbf{R}_{\mathbf{h},\mathbf{p}}$ and $\mathbf{R}_{\mathbf{p},\mathbf{p}}$ require knowledge of the channel correlation in the frequency domain. Under the assumption of wide-sense stationary uncorrelated scattering (WSSUS) channel model, the frequency correlation can be expressed as a function of the channel PDP (see [3], Sec. II-A). PDP information can be estimated from a wide-band reference signal, e.g., the *tracking reference signal* (TRS) [13]; when this is not available, the UE may simply estimate the delay spread of the channel and assume a uniform PDP, with equal power taps between $0$ and the maximum estimated delay. Clearly, this approximation results in performance degradation, because it causes the FD-LMMSE expression (2) to deviate from the true channel statistics.

Furthermore, note that the matrix inverse size in (2) is $N_{\mathrm{P}} \times N_{\mathrm{P}}$. Depending on the PRG size and the DMRS configuration, $N_{\mathrm{P}}$ may take large values. In order to reduce complexity, it may be required to limit the FD-LMMSE input size to a smaller value, i.e., $N_{\mathrm{P}}^{\max} < N_{\mathrm{P}}$. In this case, the FD-LMMSE filter for a certain target subcarrier may take as input the $N_{\mathrm{P}}^{\max}$ closest pilot subcarriers. Once again, this approximation makes the practical FD-LMMSE performance suboptimal compared to the theoretically achievable MSE. These considerations motivate our investigation of ML as a tool for refining the FD-LMMSE output.

## IV. Proposed Learning-Aided CE

In our proposed *learning-aided CE* (LCE) scheme, we introduce an additional processing step between the conventional FD-LMMSE and TD-LMMSE, as shown in Fig. 1. The LCE block takes as input the conventional FD-LMMSE output $\hat{\mathbf{h}}_l^{(\mathrm{FD})}$, of size $N_{\mathrm{SC}} = 12 N_{\mathrm{RB}}$ for each PRG and each DMRS symbol, and outputs a refined channel estimate $\hat{\mathbf{h}}_l^{(\mathrm{FD,ref})}$, of the same size as $\hat{\mathbf{h}}_l^{(\mathrm{FD})}$.

![Fig. 1: High-level view of a two-step LMMSE CE procedure with LCE refinement. In this example, the PRG size is 2 RBs.](assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig1.png)

*Fig. 1. High-level view of a two-step LMMSE CE procedure with LCE refinement. In this example, the PRG size is 2 RBs.*

### A. LCE Architecture

As shown in Fig. 2, the proposed LCE architecture consists of three parts: a pre-processing step, an inference step, and a post-processing step.

In the *pre-processing* step, the LCE input $\hat{\mathbf{h}}_l^{(\mathrm{FD})} \in \mathbb{C}^{N_{\mathrm{SC}} \times 1}$ is converted from the frequency domain to the delay domain (DD) by means of a fast Fourier transform (FFT) of size $N_{\mathrm{FFT}} = 2^{\lceil \log_2 N_{\mathrm{SC}} \rceil}$ with zero padding.

In the *inference* step, the DD channel vector $\hat{\mathbf{h}}_l^{(\mathrm{DD})} \in \mathbb{C}^{N_{\mathrm{FFT}} \times 1}$ goes through a neural network to obtain a refined channel vector $\hat{\mathbf{h}}_l^{(\mathrm{DD,ref})} \in \mathbb{C}^{N_{\mathrm{FFT}} \times 1}$. Our goal in the proposed LCE scheme is to keep complexity as low as possible, while still providing satisfactory performance. With this objective in mind, we choose a fully connected MLP architecture, with a single hidden layer. The number of nodes in the hidden layer is denoted by $N_{\mathrm{H}}$. Real and imaginary parts of the input can be stacked together, such that the MLP input and output layers consist of $2 N_{\mathrm{FFT}}$ nodes. Alternatively, the same MLP can be sequentially applied to real and imaginary parts, which, under Rayleigh fading, are expected to share the same statistical distribution. In this case, the number of input/output nodes is reduced to $N_{\mathrm{FFT}}$.

The activation functions are, respectively, a rectified linear unit (ReLU) function $R(x) \triangleq \max(0, x)$ for the hidden layer, and a linear function for the output layer. As such, the MLP end-to-end input/output equations can be summarized as

$$\hat{\mathbf{h}}_l^{(\mathrm{out})} = \mathbf{W}^{(2)} R\left(\mathbf{W}^{(1)} \hat{\mathbf{h}}_l^{(\mathrm{in})} + \mathbf{b}^{(1)}\right) + \mathbf{b}^{(2)}, \tag{3}$$

where $\hat{\mathbf{h}}_l^{(\mathrm{in})}$ and $\hat{\mathbf{h}}_l^{(\mathrm{out})}$ represent the real and/or imaginary parts of $\hat{\mathbf{h}}_l^{(\mathrm{DD})}$ and $\hat{\mathbf{h}}_l^{(\mathrm{DD,ref})}$, respectively.

In the *post-processing* step, the complex MLP output $\hat{\mathbf{h}}_l^{(\mathrm{DD,ref})} \in \mathbb{C}^{N_{\mathrm{FFT}} \times 1}$ (consisting of real and imaginary parts) is converted back to the FD by an inverse FFT with "unpadding". The resulting refined FD output $\hat{\mathbf{h}}_l^{(\mathrm{FD,ref})} \in \mathbb{C}^{N_{\mathrm{SC}} \times 1}$ is passed for further processing to TD-LMMSE, in lieu of the original $\hat{\mathbf{h}}_l^{(\mathrm{FD})}$.

![Fig. 2: Detailed block diagram of the proposed LCE scheme.](assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig2.png)

*Fig. 2. Detailed block diagram of the proposed LCE scheme.*

### B. Training Procedure

The proposed LCE MLP is trained offline, so that the training procedure does not affect the complexity of LCE at run-time. The purpose of training is to learn the coefficients $\mathbf{\Theta} = \left\{ \mathbf{W}^{(1)}, \mathbf{W}^{(2)}, \mathbf{b}^{(1)}, \mathbf{b}^{(2)} \right\}$ used in (3). Multiple sets of coefficients may be trained for different operation scenarios, depending on, e.g., SNR range, delay spread, DMRS configuration, presence of a line-of-sight (LOS) component, etc. The number of coefficient sets can be determined based on the following considerations: (i) the available memory to store the coefficients at the receiver; (ii) the ability of the receiver to differentiate potential operation scenarios at run-time.

The training procedure requires the generation of a dataset consisting of pairs of estimated channels samples after the conventional FD-LMMSE step, and the corresponding reference channel values to be used as labels. The dataset can be generated by computer simulations (where reference channel values are known) or from field data (in this case, the reference channel values can be obtained from accurate measurements).

In general, denote by $\mathbf{h}_l^{(\mathrm{FD})}[i] \in \mathbb{C}^{N_{\mathrm{SC}} \times 1}$ the $i$-th realization of the reference channel vector for layer $l$ on $N_{\mathrm{SC}}$ subcarriers, and by $\hat{\mathbf{h}}_l^{(\mathrm{FD})}[i] \in \mathbb{C}^{N_{\mathrm{SC}} \times 1}$ the corresponding estimated channel vector (i.e., the FD-LMMSE output) on the same $N_{\mathrm{SC}}$ subcarriers. Let $N \approx 10^6$ be the dataset size and $L$ be the total number of configured data layers. To be consistent with the architecture of Fig. 2, samples in the training dataset undergo conversion to the DD, i.e., we obtain $\mathbf{h}_l^{(\mathrm{DD})}[i] \in \mathbb{C}^{N_{\mathrm{FFT}} \times 1}$ and $\hat{\mathbf{h}}_l^{(\mathrm{DD})}[i] \in \mathbb{C}^{N_{\mathrm{FFT}} \times 1}$ by FFT with zero-padding. Therefore, the dataset is defined as

$$\mathcal{D} = \left\{ \mathbf{h}_l^{(\mathrm{DD})}[i], \hat{\mathbf{h}}_l^{(\mathrm{DD})}[i] \right\} \tag{4}$$

where $i \in \{1, \dots, N\}$ and $l \in \{1, \dots, L\}$. The samples in the dataset are randomly shuffled before the training procedure. The channel samples should cover a variety of conditions within the desired training scenario, for each weight set: e.g., multiple channel profiles, UE speeds, SNR values, etc. Training is performed by the Adam optimizer with a learning rate $\lambda = 10^{-5}$ and $600$ epochs. The loss function is the normalized mean square error (NMSE) with respect to the reference channel $\mathbf{h}_l^{(\mathrm{DD})}[i]$.

### C. Complexity Analysis

The proposed LCE scheme requires a total of $4 N_{\mathrm{FFT}} N_{\mathrm{H}}$ real multiplications for real and imaginary forward propagation (3). Therefore, given that $N_{\mathrm{FFT}} = 2^{\lceil \log_2 N_{\mathrm{SC}} \rceil}$, complexity scales approximately linearly with the number of subcarriers. In addition, the pre-processing and post-processing steps based on FFT/IFFT have complexity $O(N_{\mathrm{FFT}} \log(N_{\mathrm{FFT}}))$. Considering that FD-LMMSE (2) has cubic complexity in the number of pilot subcarriers, i.e., $O(N_{\mathrm{P}}^3)$, we conclude that LCE involves a moderate complexity increase compared to conventional CE.

## V. Simulation Results

In this section, we evaluate the proposed LCE algorithm using a realistic 5G NR link-level simulator, in terms of CE NMSE and block error rate (BLER). We consider two case studies: (i) lack of PDP knowledge; (ii) reduced FD-LMMSE input size. In both cases, we will show that LCE is able to close most of the gap between the ideal LMMSE and its suboptimal versions.

### A. Case Study 1: Non-ideal PDP Information

For the first case study, we compare the performance of FD-LMMSE CE with ideal PDP information against FD-LMMSE CE with uniform PDP assumption. For uniform PDP, it is assumed that UE only knows the maximum delay of the channel ($D$) but has no knowledge of the actual delay profile; therefore, the PDP consists of equal-power coefficients between $0$ and $D$. This results in a mismatch between the actual channel statistics and the values of $\mathbf{R}_{\mathbf{h},\mathbf{p}}$ and $\mathbf{R}_{\mathbf{p},\mathbf{p}}$ applied in (2). All other parameters are ideal: the input size is $N_{\mathrm{P}} = 12$ (i.e., the total number of DMRS subcarriers within 2 RBs) and the noise variance $\sigma^2$ is assumed to be known.

As shown in Fig. 3, inaccurate PDP knowledge results in a gap of about $1.5\text{ dB}$ in terms of CE NMSE, which translates to an SNR gap of almost $1\text{ dB}$ at $10\%$ BLER (see numbers in square brackets). In this example, the channel profile is TDL-C [14], with a maximum delay $D = 2.08\ \mu\text{s}$; the UE speed is $50\text{ km/h}$, corresponding to a Doppler frequency of $162\text{ Hz}$ at $f = 3.5\text{ GHz}$; the number of data layers is $2$; and DMRS is configured as shown in Fig. 1.

LCE is trained on a dataset containing channel samples from various channel profiles, for two SNR ranges. The estimated channel samples are obtained by FD-LMMSE CE with uniform PDP. For LCE, the hidden layer consists of $N_{\mathrm{H}} = 32$ nodes. The results of Fig. 3 show that LCE significantly reduces the gap between uniform and ideal PDP: in terms of CE NMSE, the gap is reduced to around $0.4\text{ dB}$, and in terms of BLER it is reduced to $0.16\text{ dB}$. Note that CE NMSE does not entirely dictate the BLER performance, which depends on the symbol detector and on channel decoding; however, we usually observe a high correlation between CE NMSE and BLER results, at least when the symbol detector is close to maximum-likelihood. Finally, it is worth mentioning that Fig. 3 is just an example of performance, but the same trend is observed in many other scenarios (channel profiles, number of layers, etc.). This confirms that the proposed LCE scheme has good generalization properties.

![Fig. 3: Example of performance of LCE with non-ideal PDP information. Top: CE NMSE; bottom: BLER.](assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig3.png)

*Fig. 3. Example of performance of LCE with non-ideal PDP information. Top: CE NMSE; bottom: BLER.*

### B. Case Study 2: Non-ideal LMMSE Input Size

For the second case study, we are interested in reducing the complexity of FD-LMMSE by choosing a suboptimal input size $N_{\mathrm{P}}^{\max} < N_{\mathrm{P}}$, as discussed in Sec. III-B. We will show that LCE, when applied on top of a reduced-size FD-LMMSE, approaches the performance of a full-size FD-LMMSE while avoiding a computationally expensive matrix inversion.

Specifically, considering the pilot configuration of Fig. 1, the full-size FD-LMMSE matrix inverse in (2) is $N_{\mathrm{P}} \times N_{\mathrm{P}} = 12 \times 12$. Now, for complexity reduction, assume that a reduced-size FD-LMMSE with $N_{\mathrm{P}}^{\max} = 6$ is used, such that the matrix inverse dimension is half of the original one. For each target subcarrier, the reduced-size FD-LMMSE filter takes as input only $N_{\mathrm{P}}^{\max}$ out of the $N_{\mathrm{P}}$ pilot subcarriers available in a PRG of size $N_{\mathrm{RB}} = 2$.

Results in Fig. 4 refer to channel profile TDL-B [14], with a maximum delay $D = 1.74\ \mu\text{s}$; all other configurations are the same as in the previous subsection. In order to isolate the impact of the input size, we assume PDP and SNR estimation to be ideal. Without LCE, the gap between the reduced-size FD-LMMSE (i.e., "6-tap" in the legend) and the full-size FD-LMMSE ("12-tap") is of more than $1\text{ dB}$ in terms of NMSE and $2.6\text{ dB}$ in terms of SNR at $10\%$ BLER. Then, we trained LCE with a dataset of channel estimates obtained using reduced-size FD-LMMSE. When LCE is applied, the performance gap from full-size FD-LMMSE is drastically reduced to around $0.3\text{ dB}$ in terms of CE NMSE, and to $0.75\text{ dB}$ in terms of SNR gap at $10\%$ BLER. This example illustrates that LCE can enhance the performance of a suboptimal FD-LMMSE with a specific input size. Different performance/complexity tradeoffs can be explored by choosing different values of $N_{\mathrm{P}}^{\max}$.

![Fig. 4: Example of performance of LCE with non-ideal LMMSE input size. Top: CE NMSE; bottom: BLER.](assets/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_fig4.png)

*Fig. 4. Example of performance of LCE with non-ideal LMMSE input size. Top: CE NMSE; bottom: BLER.*

## VI. Conclusions

We have proposed a learning-aided CE scheme where the output of LMMSE in the frequency domain is refined by means of a low-complexity neural network. The proposed scheme can be easily integrated into the CE block of state-of-the art 5G NR receivers (or other OFDM-based devices).

The results shown in this paper give insights into the potential of learning-aided CE to overcome the impact of non-ideal parameters in conventional LMMSE CE. In particular, we have shown by realistic numerical examples that our proposed LCE scheme can close the gap deriving from lack of PDP knowledge or from a suboptimal LMMSE input size. Both are common approximations encountered in practical LMMSE CE implementations for 5G NR receivers.

As a result, LCE is a promising solution whereby the receiver can attain near-optimal LMMSE performance. The complexity increase involved by LCE is moderate (at least an order of magnitude less than that of LMMSE itself); in addition, LCE may even result in a net complexity reduction when compared to other CE enhancements which require, e.g., a larger input size to achieve comparable performance.

## References

1. J. J. Beek, O. Edfors, M. Sandell, S. K. Wilson, and P. O. Borjesson, "On channel estimation in OFDM systems," in *IEEE 45th Vehicular Technology Conference (VTC)*, Chicago, IL, USA, 1995.
2. Y. Liu, Z. Tan, H. Hu, L. J. Cimini and G. Y. Li, "Channel Estimation for OFDM," in *IEEE Commun. Surveys & Tutorials*, vol. 16, no. 4, 2014.
3. Y. Choi, J. H. Bae and J. Lee, "Low-Complexity 2D LMMSE Channel Estimation for OFDM Systems," *IEEE 82nd Vehicular Technology Conference (VTC2015-Fall)*, Boston, MA, USA, 2015.
4. M. Soltani, V. Pourahmadi, A. Mirzaei and H. Sheikhzadeh, "Deep Learning-Based Channel Estimation," in *IEEE Communications Letters*, vol. 23, no. 4, 2019.
5. Y. Liao, Y. Hua, X. Dai, H. Yao and X. Yang, "ChanEstNet: A Deep Learning Based Channel Estimation for High-Speed Scenarios," *IEEE International Conference on Communications (ICC)*, Shanghai, China, 2019.
6. Q. Bai, J. Wang, Y. Zhang and J. Song, "Deep Learning-Based Channel Estimation Algorithm Over Time Selective Fading Channels," in *IEEE Trans. on Cognitive Comm. and Networking*, vol. 6, no. 1, 2020.
7. C.-J. Chun, J.-M. Kang and I.-M. Kim, "Deep Learning-Based Channel Estimation for Massive MIMO Systems," in *IEEE Wireless Communications Letters*, vol. 8, no. 4, 2019.
8. L. Li, H. Chen, H. -H. Chang and L. Liu, "Deep Residual Learning Meets OFDM Channel Estimation," in *IEEE Wireless Communications Letters*, vol. 9, no. 5, 2020.
9. N. J. Myers, H. Kwon, Y. Ding and K. -B. Song, "Learning-aided joint time-frequency channel estimation for 5G new radio," *IEEE Global Communications Conference (GLOBECOM)*, Madrid, Spain, 2021.
10. A. K. Gizzini, M. Chafii, A. Nimr and G. Fettweis, "Enhancing Least Square Channel Estimation Using Deep Learning," *IEEE 91st Vehicular Technology Conference (VTC2020-Spring)*, Antwerp, Belgium, 2020.
11. Q. Hu, F. Gao, H. Zhang, S. Jin and G. Y. Li, "Deep Learning for Channel Estimation: Interpretation, Performance, and Comparison," in *IEEE Transactions on Wireless Communications*, vol. 20, no. 4, 2021.
12. F. Penna, H. Kwon and D. Bai, "Noise Variance Estimation in 5G NR Receivers: Bias Analysis and Compensation," *IEEE Global Communications Conference (GLOBECOM)*, Madrid, Spain, 2021.
13. 3GPP Technical Specification 38.211: "NR Physical channels and modulation", v18.0.0, 2023.
14. 3GPP Technical Specification 38.901: "Study on channel model for frequencies from 0.5 to 100 GHz", v17.0.0, 2022.

---
*979-8-3503-8741-4/24/$31.00 ©2024 IEEE*
