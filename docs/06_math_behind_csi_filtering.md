# Mathematical Foundations of Through-Wall Wi-Fi CSI Signal Processing & Deep Residual Denoising

**Author:** Abdellah Sebti  
**Project:** Through-Wall Wi-Fi CSI Denoising (`ResUNet2D` / `ResUNet2DPro`)  
**Codebase Grounding:** `src/dsp/csi_filters.py`, `src/datasets/unified_csi.py`, `src/models/unet2d.py`, `src/models/unet2d_pro.py`, `src/losses/hybrid_loss.py`, `src/metrics/signal_metrics.py`, `src/stress_test_csi.py`

---

## 1. Global Notation & Variable Glossary

Every symbol used across this monograph and the repository source code is listed below with its exact mathematical domain, role, and code default.

| Symbol | Domain / Shape | Physical / Algorithmic Meaning | Code Default / Value |
| --- | --- | --- | --- |
| $B$ | $\mathbb{N}$ | Mini-batch size (number of CSI matrices processed in parallel) | `32` or `64` |
| $C$ | $\mathbb{N}$ | Total channel count ($C = N_{\text{ant}} \times K$ subcarriers/antenna pairs) | `90` (unified), `342` (NTU-Fi) |
| $K$ | $\mathbb{N}$ | Number of OFDM subcarriers per antenna pair | `30` (Intel 5300), `114` (Atheros) |
| $N_{\text{ant}}$ | $\mathbb{N}$ | Number of Tx–Rx antenna pairs | `3` ($3 \times 30 = 90$) |
| $T$ | $\mathbb{N}$ | Number of CSI packet timestamps in one observation window | `256` (unified), `250` (UT-HAR) |
| $f_s$ | $\mathbb{R}_{>0}$ | Packet sampling frequency (Hz) | `100.0` Hz |
| $\Delta t_s$ | $\mathbb{R}_{>0}$ | Inter-packet sampling period, $\Delta t_s = 1 / f_s$ | `0.01` s |
| $t$ | $\{0,\dots,T-1\}$ | Discrete packet index (or continuous time $t / f_s$ in seconds) | $2.56$ s window |
| $c$ | $\{0,\dots,C-1\}$ | Discrete channel / subcarrier index | $0 \le c < 90$ |
| $f_k$ | $\mathbb{R}_{>0}$ | Center frequency of the $k$-th OFDM subcarrier | 2.4 / 5 GHz ISM band |
| $f_c$ | $\mathbb{R}_{>0}$ | Carrier frequency of the Wi-Fi link | $2.4\times 10^9$ or $5\times 10^9$ Hz |
| $v_0$ | $\mathbb{R}_{>0}$ | Speed of light in vacuum (written $v_0$ to avoid collision with channel index $c$) | $3\times 10^8$ m/s |
| $\tau_l, \tau_m(t)$ | $\mathbb{R}_{\ge 0}$ | Propagation delay of static path $l$ or dynamic path $m$ at time $t$ | seconds |
| $\alpha_l, \beta_m(t)$ | $\mathbb{C}$ | Complex attenuation coefficients for static and dynamic paths | — |
| $f_D(t)$ | $\mathbb{R}$ | Doppler frequency shift induced by target motion | $0.15$–$20$ Hz (human) |
| $H(f_k, t)$ | $\mathbb{C}$ | Complex Channel Frequency Response (CFR) | amplitude + phase |
| $X$ | $\mathbb{R}^{C \times T}$ | Observed corrupted CSI amplitude matrix (network input) | `float32` |
| $Y$ | $\mathbb{R}^{C \times T}$ | Clean reference CSI amplitude matrix (ground-truth target) | `float32` |
| $\hat{Y}$ | $\mathbb{R}^{C \times T}$ | Denoised CSI estimate produced by classical DSP or neural network | `float32` |
| $f_\theta(X)$ | $\mathbb{R}^{C \times T}$ | Residual noise map predicted by neural network with parameters $\theta$ | `14,527,537` params (`Pro`) |
| $\epsilon$ | $\mathbb{R}_{>0}$ | Numerical stability constant preventing division by zero | `1e-12` (metrics), `1e-8` (norm/STFT), `1e-6` (corr) |
| $b$ | $\mathbb{N}$ | Base feature width of `ResUNet2D` / `ResUNet2DPro` | `32` (`2D`), `64` (`Pro`) |
| $G$ | $\mathbb{N}$ | Number of channel groups in `GroupNorm` | $\min(8, C_{\text{out}})$ |
| $r_{\text{SE}}$ | $\mathbb{N}$ | Squeeze-and-Excitation channel reduction ratio | `8` ($C_{\text{mid}} = \max(C/8, 8)$) |
| $N_h$ | $\mathbb{N}$ | Number of multi-head self-attention heads in bottleneck | `8` (halved if needed to divide $8b$) |
| $N_{\text{fft}}$ | $\mathbb{N}$ | FFT window size for Multi-Resolution STFT loss | $\{128, 256, 512\}$ |
| $L_{\text{hop}}$ | $\mathbb{N}$ | STFT hop length | $N_{\text{fft}} / 4$ |
| $\lambda_{\text{time}}, \lambda_{\text{stft}}, \lambda_{\text{corr}}, \lambda_{\text{grad}}$ | $\mathbb{R}_{\ge 0}$ | Hybrid loss component weights | `1.0`, `0.25`, `0.25`, `0.10` |

---

## 2. Physical Model of Through-Wall Wi-Fi CSI

### 2.1 Complex Multipath Channel Frequency Response

In an OFDM Wi-Fi link, the receiver measures the complex Channel Frequency Response $H(f_k, t)$ across subcarrier $f_k$ at packet time $t$:

$$H(f_k, t) = \underbrace{\sum_{l \in \mathcal{S}} \alpha_l \, e^{-j 2\pi f_k \tau_l}}_{\text{static paths } H_s(f_k)} + \underbrace{\sum_{m \in \mathcal{D}} \beta_m(t) \, e^{-j 2\pi f_k \tau_m(t)}}_{\text{dynamic paths } H_d(f_k, t)} + w(f_k, t)$$

- $\mathcal{S}$ indexes **static multipath components** (walls, ceiling, floor, furniture) whose delays $\tau_l$ and complex gains $\alpha_l$ remain constant across the short observation window $T / f_s \approx 2.56\text{ s}$.
- $\mathcal{D}$ indexes **dynamic multipath components** scattered off moving bodies (walking limbs, hand gestures, chest expansion during respiration), whose path delays $\tau_m(t)$ vary continuously with time.
- $w(f_k, t) \in \mathbb{C}$ models receiver thermal noise, wall-attenuation floor noise, and RF front-end interference.

### 2.2 Doppler Shift Kinematics

When a reflector moves along a path whose total propagation length is $d_m(t) = v_0 \tau_m(t)$, the instantaneous phase rotation of the $m$-th dynamic path produces a Doppler frequency shift:

$$\phi_m(t) = -2\pi f_c \tau_m(t) \implies f_D(t) = \frac{1}{2\pi}\frac{d\phi_m(t)}{dt} = -\frac{f_c}{v_0}\frac{d d_m(t)}{dt}$$

For human motion at $f_c = 5\text{ GHz}$ ($v_0 / f_c = \lambda_w = 0.06\text{ m}$):
- **Breathing** ($|v| \approx 0.01\text{–}0.03\text{ m/s}$): $|f_D| \approx 0.15\text{–}0.5\text{ Hz}$.
- **Gestures & slow walking** ($|v| \approx 0.1\text{–}1.2\text{ m/s}$): $|f_D| \approx 1.5\text{–}20\text{ Hz}$.

Through-wall attenuation weakens the dynamic term $H_d$ relative to the static wall reflection $H_s$ and receiver noise $w$, making raw amplitude matrices $X_{c,t} = |H(f_k, t)|$ heavily dominated by DC offsets, broadband noise, and hardware artifacts.

---

## 3. Phase Sanitization (CFO, SFO & PDD Calibration)

Implemented in `src/dsp/csi_filters.py::sanitize_phase(phase)`.

Raw measured CSI phase $\hat{\phi}_k(t)$ across subcarrier index $k \in \{0,\dots,K-1\}$ is corrupted by three unknown hardware offsets: Carrier Frequency Offset (CFO), Sampling Frequency Offset (SFO, $\Delta t$), and Packet Detection Delay (PDD, $\beta(t)$):

$$\hat{\phi}_k(t) = \phi_k(t) + 2\pi \frac{k \Delta t}{N} + \beta(t) + z_k(t)$$

where $\phi_k(t)$ is the true propagation phase, $N$ is the OFDM FFT size, and $z_k(t)$ is measurement noise.

1. **Subcarrier phase unwrapping:** Removes $2\pi$ wrap discontinuities along the subcarrier axis (`np.unwrap(phase, axis=0)`), yielding $\phi_k^{(u)}(t)$.
2. **Linear slope estimate:**
   $$s(t) = \frac{\phi_{K-1}^{(u)}(t) - \phi_0^{(u)}(t)}{\max(k_{K-1} - k_0,\, 1)}$$
3. **Mean offset estimate:**
   $$\mu_\phi(t) = \frac{1}{K}\sum_{i=0}^{K-1} \phi_i^{(u)}(t)$$
4. **Sanitized phase:**
   $$\tilde{\phi}_k(t) = \phi_k^{(u)}(t) - k \cdot s(t) - \mu_\phi(t)$$

Because the slope term $2\pi \frac{k \Delta t}{N}$ and constant shift $\beta(t)$ are affine functions of subcarrier index $k$, subtracting the best-fit line cancels CFO/SFO/PDD while preserving non-linear multipath phase variations.

---

## 4. Multi-Hardware Tensor Harmonization & Normalization

Implemented in `src/datasets/unified_csi.py`.

Different Wi-Fi sensing datasets have different antenna/subcarrier layouts:
- **UT-HAR (Intel 5300):** $(90, 250)$
- **NTU-Fi_HAR & NTU-Fi-HumanID (Atheros):** $(342, 2000)$ subsampled by $4\times$ to $(342, 500)$
- **Widar 3.0 BVP:** $(22, 400)$ transposed to $(400, 22)$
- **Synthetic through-wall CSI:** $(30, 256)$

### 4.1 Bilinear Resampling

Each raw matrix $A \in \mathbb{R}^{C_0 \times T_0}$ is mapped to unified dimensions $(C, T) = (90, 256)$ via 2D bilinear interpolation (`F.interpolate(..., mode="bilinear", align_corners=False)`):

$$A'(c, t) = \sum_{u \in \{0,1\}} \sum_{v \in \{0,1\}} w_{uv}(c, t)\, A(c_0 + u, t_0 + v)$$

### 4.2 Per-Subcarrier DC Removal & Unit-Variance Scaling

To remove static wall/furniture reflections and harmonize amplitude scales across chipsets, `_normalize_csi` computes:

$$\mu_c = \frac{1}{T}\sum_{t=0}^{T-1} A'_{c,t}, \qquad \bar{A}_{c,t} = A'_{c,t} - \mu_c$$

$$\sigma_A = \sqrt{\frac{1}{CT}\sum_{c=0}^{C-1}\sum_{t=0}^{T-1}\left(\bar{A}_{c,t} - \bar{\mu}\right)^2}, \qquad Y_{c,t} = \frac{\bar{A}_{c,t}}{\sigma_A + 10^{-8}}$$

where $\bar{\mu}$ is the global mean across all $(c,t)$ entries (already $0$ after row centering). Subtracting $\mu_c$ from `clean` *before* normalization ensures both $X$ and $Y$ are zero-mean per subcarrier.

---

## 5. Classical DSP Baseline Pipeline

Implemented in `src/dsp/csi_filters.py::classical_csi_baseline(csi, fs=100.0)`.

The classical baseline chains three sequential stages:

$$X \xrightarrow{\text{1. Mean Removal}} X^{(1)} \xrightarrow{\text{2. Hampel Filter}} X^{(2)} \xrightarrow{\text{3. Zero-Phase Butterworth}} \hat{Y}_{\text{DSP}}$$

### 5.1 Stage 1 — Static Clutter Subtraction

$$X^{(1)}_{c,t} = X_{c,t} - \frac{1}{T}\sum_{\tau=0}^{T-1} X_{c,\tau}$$

### 5.2 Stage 2 — Robust Hampel Outlier Filter

For each channel $c$ and packet index $t$, define a sliding symmetric window $\mathcal{W}_t = [\max(0, t-h),\, \min(T, t+h+1))$ with window length $w = 7$ ($h = \lfloor w/2 \rfloor = 3$) and threshold $n_\sigma = 3.0$:

$$m_{c,t} = \operatorname{median}_{\tau \in \mathcal{W}_t}\!\left(X^{(1)}_{c,\tau}\right)$$

$$\text{MAD}_{c,t} = \operatorname{median}_{\tau \in \mathcal{W}_t}\!\left(\left|X^{(1)}_{c,\tau} - m_{c,t}\right|\right), \qquad \sigma_{c,t} = 1.4826 \cdot \text{MAD}_{c,t} + 10^{-8}$$

$$X^{(2)}_{c,t} = \begin{cases} m_{c,t}, & \text{if } \left|X^{(1)}_{c,t} - m_{c,t}\right| > n_\sigma \sigma_{c,t}, \\ X^{(1)}_{c,t}, & \text{otherwise.} \end{cases}$$

The factor $1.4826 = 1 / \Phi^{-1}(0.75)$ makes the scaled MAD a consistent estimator of the Gaussian standard deviation $\sigma$ while resisting extreme impulse spikes.

### 5.3 Stage 3 — Zero-Phase 4th-Order Butterworth Bandpass

A digital 4th-order Butterworth bandpass filter is constructed with normalized cutoff frequencies:

$$\omega_{\text{low}} = \frac{0.15}{f_s / 2}, \qquad \omega_{\text{high}} = \frac{\min(20.0,\, 0.45 f_s)}{f_s / 2}$$

Its analog prototype squared magnitude response is maximally flat in the passband:

$$|H_{\text{BW}}(j\Omega)|^2 = \frac{1}{1 + \left(\Omega / \Omega_c\right)^{2n}}, \qquad n = 4$$

Applying the filter forward and backward (`scipy.signal.filtfilt`) yields an effective 8th-order magnitude response $|H_{\text{eff}}(e^{j\omega})| = |H(e^{j\omega})|^2$ with **identically zero phase shift**: $\angle H_{\text{eff}}(e^{j\omega}) = 0$.

---

## 6. Corruption & Extreme Stress-Test Mathematical Models

Implemented in `src/datasets/unified_csi.py` (`--hard-aug`) and `src/stress_test_csi.py` (`--suite standard|hard_hell|all`). Every corrupted matrix is re-centered per subcarrier before input.

1. **Additive White Gaussian Noise (AWGN) at target SNR $S_{\text{dB}}$:**
   $$P_Y = \frac{1}{CT}\sum_{c,t} Y_{c,t}^2 + 10^{-12}, \qquad \sigma_n = \sqrt{\frac{P_Y}{10^{S_{\text{dB}}/10}}}, \qquad X = Y + \mathcal{N}(0, \sigma_n^2)$$
2. **In-band Fan / AC Clutter** (deliberately inside the $1\text{–}2\text{ Hz}$ human motion band):
   $$s(c) = \cos\!\left(\frac{3\pi c}{C-1} + \psi_s\right), \qquad e(t) = 0.75 + 0.25\sin(2\pi \cdot 0.35\, t_s)$$
   $$w_{\text{fan}}(t) = e(t)\!\left[\sin(2\pi f_0 t_s + \psi_0) + 0.45\sin(4\pi f_0 t_s + 0.7)\right], \qquad \Delta X_{c,t} = A_{\text{fan}}\, s(c)\, w_{\text{fan}}(t)$$
   with $f_0 \sim \mathcal{U}(1.0, 1.8)\text{ Hz}$ and $t_s = t / f_s$.
3. **AGC Gain Step + Broadband Impulse Bursts:**
   At random cut index $t_{\text{cut}} \in [T/3, 2T/3)$, multiply $X_{:, t_{\text{cut}}:} \leftarrow g \cdot X_{:, t_{\text{cut}}:} + \delta_{\text{off}}$ ($g \in [1.4, 2.2]$), then add $N_{\text{spk}}$ random vertical spikes of magnitude $M \sim \mathcal{U}(2.5, 6.0)$ across all subcarriers at selected times $t_i$.
4. **Packet Dropout Bursts:**
   Zero entire time columns $X_{:, s:s+w} = 0$ until the fraction of zeroed packets reaches $\rho_{\text{drop}}$ (`0.05–0.45` in training, `0.25` / `0.50` in stress tests).
5. **Dead Subcarrier Bands (Frequency-Selective Fading):**
   Zero contiguous horizontal bands $X_{s:s+w, :} = 0$ ($w \in [3, 9]$) until fraction $\rho_{\text{dead}}$ (`0.10–0.35` in training, `0.30` in stress tests).
6. **BLE / Linear FM Chirp Jammer:**
   Sweeps frequency linearly from $f_0 \sim \mathcal{U}(0.5, 2.0)\text{ Hz}$ to $f_1 \sim \mathcal{U}(15, 40)\text{ Hz}$ across duration $D = (T-1)/f_s$:
   $$\theta_{\text{ch}}(t_s) = 2\pi\!\left(f_0 t_s + \frac{f_1 - f_0}{2D} t_s^2\right) + \psi_0, \qquad \Delta X_{c,t} = A_{\text{ch}}\cos\!\left(\frac{4\pi c}{C-1} + \psi_s\right)\sin\theta_{\text{ch}}(t_s)$$
7. **Non-Linear ADC Saturation Clipping:**
   $$X_{\text{clip}} = \operatorname{clip}\!\left(g_{\text{clip}} \cdot X,\; -L_{\text{clip}},\; +L_{\text{clip}}\right)$$
8. **Multi-Person Overlap (Co-Channel Interference):**
   $$X = Y + \gamma_2 Y^{(2)} + \gamma_3 Y^{(3)}$$
   where $Y^{(2)}, Y^{(3)}$ are independent normalized CSI matrices drawn from distinct samples ($\gamma_2 \in [0.30, 0.70]$ in training; $\gamma_2 = 0.70$ in 2-person test; $\gamma_2 = 0.60, \gamma_3 = 0.45$ in 3-person crowd test).
9. **Clean Identity Pass-Through (`hard_aug` probability $12\%$):**
   $$X = Y \quad \text{(targets } f_\theta(Y) \approx 0\text{)}$$

---

## 7. Deep Learning Residual Architecture (`ResUNet2D` & `ResUNet2DPro`)

Implemented in `src/models/unet2d.py` and `src/models/unet2d_pro.py`.

### 7.1 Physics-Informed 3-Channel Input (`ResUNet2DPro`)

Given raw input tensor $X \in \mathbb{R}^{B \times C \times T}$, `_build_physics_channels` constructs a 3-channel image $\mathbf{F} \in \mathbb{R}^{B \times 3 \times C \times T}$ on-the-fly inside `forward()`:

- **Channel 0 (Amplitude):** $F^{(0)}_{c,t} = X_{c,t}$
- **Channel 1 (Backward Time Derivative):** $F^{(1)}_{c,t} = X_{c,t} - X_{c,t-1}$ (left-padded with $0$ at $t=0$). Highlights vertical AGC spikes, gain steps, and packet dropout edges.
- **Channel 2 (Backward Subcarrier Derivative):** $F^{(2)}_{c,t} = X_{c,t} - X_{c-1,t}$ (top-padded with $0$ at $c=0$). Highlights horizontal dead-subcarrier boundaries and spatial fan clutter modes.

### 7.2 Building Block: `ResSEBlock2D`

Each encoder, bottleneck, and decoder stage uses `ResSEBlock2D(in_ch, out_ch, dropout)`:

1. **Group Normalization (`GroupNorm`):** Partition channels into $G = \min(8, C_{\text{out}})$ groups. For feature map $u \in \mathbb{R}^{C_{\text{out}} \times H \times W}$, each group $g$ is normalized independently of batch size $B$:
   $$\hat{u}_{g} = \gamma_g \frac{u_g - \mu_g}{\sqrt{\sigma_g^2 + \epsilon}} + \beta_g$$
2. **SiLU (Swish) Activation:**
   $$\operatorname{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$$
3. **Squeeze-and-Excitation (`SEBlock2D`) Channel Attention:**
   $$z_k = \frac{1}{HW}\sum_{h=0}^{H-1}\sum_{w=0}^{W-1} h_{k,h,w}, \qquad \mathbf{a} = \sigma\!\left(W_2 \operatorname{SiLU}(W_1 \mathbf{z})\right) \in (0, 1)^{C_{\text{out}}}$$
   with hidden dimension $C_{\text{mid}} = \max(C_{\text{out}} / 8, 8)$, rescaling each channel by $\tilde{h}_{k,h,w} = a_k \cdot h_{k,h,w}$.
4. **Residual Skip Path:**
   $$y = \operatorname{SiLU}\!\left(\operatorname{SE}\!\left(\operatorname{GN}_2\!\left(\operatorname{Conv}_2\!\left(\operatorname{Drop}_{2D}\!\left(\operatorname{SiLU}\!\left(\operatorname{GN}_1\!\left(\operatorname{Conv}_1(x)\right)\right)\right)\right)\right)\right) + P(x)\right)$$
   where $P(x) = x$ if $C_{\text{in}} = C_{\text{out}}$, else a $1\times 1$ `Conv2d` projection.

### 7.3 Multi-Scale Spatial Dimensions (`ResUNet2DPro`, $b = 64$, Input $90 \times 256$)

| Stage | Module | Output Shape $(B, C_{\text{feat}}, H, W)$ | Down/Upsampling |
| --- | --- | --- | --- |
| Input | Physics stack | $(B, 3, 90, 256)$ | — |
| Encoder 1 | `enc1` | $(B, 64, 90, 256)$ | — |
| Encoder 2 | `enc2` | $(B, 128, 45, 128)$ | `MaxPool2d(2, 2)` |
| Encoder 3 | `enc3` | $(B, 256, 22, 64)$ | `MaxPool2d(2, 2)` |
| Bottleneck | `bn_pre` → `bn_attn` → `bn_post` | $(B, 512, 11, 32)$ | `MaxPool2d(2, 2)` ($352$ tokens) |
| Decoder 3 | `up3` + concat(`enc3`) → `dec3` | $(B, 256, 22, 64)$ | Bilinear + $1\times 1$ conv |
| Decoder 2 | `up2` + concat(`enc2`) → `dec2` | $(B, 128, 45, 128)$ | Bilinear + $1\times 1$ conv |
| Decoder 1 | `up1` + concat(`enc1`) → `dec1` | $(B, 64, 90, 256)$ | Bilinear + $1\times 1$ conv |
| Output | `head` (`1×1 Conv2d`) | $(B, 90, 256)$ | Residual: $\hat{Y} = X - \text{head}(d_1)$ |

Total trainable parameters for `ResUNet2DPro` ($b=64$): **14,527,537** (vs. **3,109,025** for `ResUNet2D`, $b=32$).

### 7.4 Bottleneck 2D Global Self-Attention & Sinusoidal Positional Encoding

At bottleneck resolution $(H, W) = (11, 32)$ and channel width $C_b = 8b = 512$, the feature map is flattened into $L = H \cdot W = 352$ tokens $\mathbf{Z} \in \mathbb{R}^{B \times L \times C_b}$.

Parameter-free 2D sinusoidal positional encoding $\mathbf{P} \in \mathbb{R}^{1 \times L \times C_b}$ splits $C_b$ into height and width frequencies:

$$d_h = \frac{\lfloor C_b / 2 \rfloor}{2}, \qquad d_w = \frac{C_b - \lfloor C_b / 2 \rfloor}{2}$$

$$\omega^{(h)}_i = 10000^{-i / \max(d_h, 1)}, \qquad \omega^{(w)}_j = 10000^{-j / \max(d_w, 1)}$$

$$\mathbf{P}_{h,w} = \big[\sin(h\,\boldsymbol{\omega}^{(h)}),\; \cos(h\,\boldsymbol{\omega}^{(h)}),\; \sin(w\,\boldsymbol{\omega}^{(w)}),\; \cos(w\,\boldsymbol{\omega}^{(w)})\big]$$

Pre-norm Multi-Head Self-Attention with $N_h = 8$ heads ($d_k = C_b / N_h = 64$) computes:

$$\mathbf{T} = \operatorname{LayerNorm}(\mathbf{Z} + \mathbf{P}), \qquad \operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

$$\mathbf{Z}' = \mathbf{Z} + \operatorname{MHA}(\mathbf{T}, \mathbf{T}, \mathbf{T}), \qquad \mathbf{Z}'' = \mathbf{Z}' + \operatorname{FFN}(\operatorname{LayerNorm}(\mathbf{Z}'))$$

Because every bottleneck token attends to every other token across the full $2.56\text{ s} \times 90\text{ subcarriers}$ field of view, the network can globally cancel sweeping FM chirps, locate repeating fan harmonics, and borrow context from live subcarriers to handle dead bands.

### 7.5 Residual Noise Prediction

$$\hat{Y} = X - f_\theta(X)$$

Rather than reconstructing the entire clean CSI matrix from scratch, the network predicts only the additive/structural interference residual $f_\theta(X)$, providing near-identity initialization and focusing gradient updates directly on noise isolation.

---

## 8. Hybrid 4-Term Objective Function

Implemented in `src/losses/hybrid_loss.py::HybridSignalLoss`.

$$\mathcal{L}(\hat{Y}, Y) = \lambda_{\text{time}}\,\mathcal{L}_{1} + \lambda_{\text{stft}}\,\mathcal{L}_{\text{MR-STFT}} + \lambda_{\text{corr}}\,\mathcal{L}_{\text{corr}} + \lambda_{\text{grad}}\,\mathcal{L}_{\text{grad}}$$

Active weights for `ResUNet2DPro` (`hardhell` fine-tune): $\lambda_{\text{time}} = 1.0$, $\lambda_{\text{stft}} = 0.25$, $\lambda_{\text{corr}} = 0.25$, $\lambda_{\text{grad}} = 0.10$.

1. **Time-Domain L1 Loss** (robust to residual outlier spikes):
   $$\mathcal{L}_1(\hat{Y}, Y) = \frac{1}{CT}\sum_{c=0}^{C-1}\sum_{t=0}^{T-1}\left|\hat{Y}_{c,t} - Y_{c,t}\right|$$

2. **Multi-Resolution STFT Loss** over $N \in \{128, 256, 512\}$ (skipping $N > T$), Hann window, hop $L_{\text{hop}} = N/4$:
   Let $S_N(\cdot)$ denote the STFT magnitude matrix across all $B \cdot C$ rows.
   $$\mathcal{L}_{\text{SC}}^{(N)} = \frac{\| S_N(Y) - S_N(\hat{Y}) \|_F}{\| S_N(Y) \|_F + 10^{-8}}, \qquad \mathcal{L}_{\text{mag}}^{(N)} = \mathcal{L}_1\!\left(\log(1 + S_N(\hat{Y})),\; \log(1 + S_N(Y))\right)$$
   $$\mathcal{L}_{\text{MR-STFT}} = \frac{1}{|\mathcal{N}_{\text{valid}}|}\sum_{N \in \mathcal{N}_{\text{valid}}}\left(\mathcal{L}_{\text{SC}}^{(N)} + \mathcal{L}_{\text{mag}}^{(N)}\right)$$

3. **AMP-Safe Pearson Correlation Shape Loss** (computed in `float32` to prevent `fp16` overflow):
   Flattening each sample $i$ to a vector of length $D = C \cdot T$ and zero-centering ($\tilde{p}_i = p_i - \bar{p}_i$, $\tilde{y}_i = y_i - \bar{y}_i$):
   $$r_i = \operatorname{clip}\!\left(\frac{\langle \tilde{p}_i, \tilde{y}_i \rangle}{\sqrt{(\|\tilde{p}_i\|_2^2 + 10^{-6})(\|\tilde{y}_i\|_2^2 + 10^{-6})}},\; -1,\; 1\right), \qquad \mathcal{L}_{\text{corr}} = \frac{1}{B}\sum_{i=1}^{B}(1 - r_i)$$

4. **2D Time + Subcarrier Gradient Edge Loss:**
   $$\mathcal{L}_{\text{grad}}(\hat{Y}, Y) = \frac{1}{2}\Big(\mathcal{L}_1(\Delta_t \hat{Y}, \Delta_t Y) + \mathcal{L}_1(\Delta_c \hat{Y}, \Delta_c Y)\Big)$$
   where $\Delta_t Y_{c,t} = Y_{c,t+1} - Y_{c,t}$ and $\Delta_c Y_{c,t} = Y_{c+1,t} - Y_{c,t}$. Preserves sharp human motion transitions while penalizing over-smoothing.

---

## 9. Evaluation Metrics & Units

Implemented in `src/metrics/signal_metrics.py` (`float64` precision):

- **Signal-to-Noise Ratio (dB):**
  $$\text{SNR}(Y, \hat{Y}) = 10\log_{10}\!\left(\frac{\frac{1}{N}\sum Y^2 + 10^{-12}}{\frac{1}{N}\sum (Y - \hat{Y})^2 + 10^{-12}}\right), \qquad \Delta\text{SNR} = \text{SNR}(Y, \hat{Y}) - \text{SNR}(Y, X)$$
  *(Note: when $X = Y$ identically in `Clean Pass-Through`, the $10^{-12}$ floor caps $\text{SNR}(Y, Y) \approx +120.0\text{ dB}$.)*
- **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{N}\sum (Y - \hat{Y})^2}$$
- **Percent Root-mean-square Difference (PRD%):**
  $$\text{PRD (\%)} = 100 \cdot \frac{\|Y - \hat{Y}\|_2}{\|Y\|_2 + 10^{-12}}$$
- **Pearson Correlation Coefficient ($r$):**
  $$r = \frac{\mathbb{E}[(Y - \mu_Y)(\hat{Y} - \mu_{\hat{Y}})]}{(\sigma_Y + 10^{-12})(\sigma_{\hat{Y}} + 10^{-12})} \in [-1, 1]$$

---

## 10. Verified Benchmarks & Why Deep 2D Residual Denoising Wins

Classical and high-end model-based filters (Butterworth, Hampel, Wiener, Kalman, wavelets) assume noise is **out-of-band**, **stationary Gaussian**, and **complete (no missing packets)**. Through-wall Wi-Fi CSI violates all three simultaneously:

- **In-band clutter (1–2 Hz fan):** `ResUNet2D v2` achieves **+9.67 dB** out (`r=0.940`) vs. Classical DSP **−3.62 dB** (`r=0.534`) on 60 unseen `UT-HAR` samples.
- **25% Packet dropout:** `v2` achieves **+9.80 dB** out (`r=0.939`) vs. DSP **−5.96 dB** (`r=0.459`).
- **AGC step + 12 bursts:** `v2` achieves **+10.99 dB** out (`r=0.964`) vs. DSP **+0.86 dB** (`r=0.617`).
- **Tier-2 "Hard Hell" (`ResUNet2DPro`, pre-fix snapshot, 120 samples):** Zero-shot wins on BLE chirp jammer (`+4.12 dB`, `r=0.856`), 30% dead subcarriers (`+1.43 dB`, `r=0.808`), 50% dropout (`+1.77 dB`, `r=0.817`), 3-person crowd (`+3.41 dB`, `r=0.764`), and Ultra Hell Mode (`+11.29 dB` gain, `r=0.408`).
- **Blind spots diagnosed & fixed in `src/datasets/unified_csi.py`:** Pre-fix `Pro` lost `−2.04 dB` on ADC saturation clipping and over-smoothed `Clean Pass-Through` to `+11.19 dB` (`RMSE=0.2952`, `r=0.951`). Adding 12% clean identity pass-through, dead subcarrier bands, BLE chirp jammers, ADC clipping, and wider packet dropout (`5%–45%`) dropped `ResUNet2DPro` validation loss immediately from **`0.7302` → `0.4906` (Epoch 1) → `0.4787` (Epoch 2)** (−34.4%).
