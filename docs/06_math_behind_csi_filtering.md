# Mathematical Foundations of Through-Wall Wi-Fi CSI Filtering

## 1. Wi-Fi Channel State Information (CSI) Model

For each OFDM subcarrier $f_k$ ($k = 1,\dots,K$) at packet time $t$, the complex channel frequency response is:

$$H(f_k, t) = \underbrace{\sum_{l \in \mathcal{S}} \alpha_l e^{-j 2\pi f_k \tau_l}}_{\text{static paths (walls, furniture)}} + \underbrace{\sum_{m \in \mathcal{D}} \beta_m(t) e^{-j 2\pi f_k \tau_m(t)}}_{\text{dynamic paths (human motion)}} + \, w(f_k, t)$$

where $\tau_m(t)$ changes over time due to walking, gestures, or chest displacement (breathing), producing a Doppler frequency shift:

$$f_D(t) = -\frac{f_c}{c} \frac{d\tau_m(t)}{dt}$$

When observing amplitude with hardware/RF noise, burst AGC spikes $s(f_k,t)$, and wall-attenuated thermal noise $w(f_k,t)$, our input tensor is $X \in \mathbb{R}^{C \times T}$ (where $C = N_{\text{ant}} \times K$ channels: $C=90$ for UT-HAR, $C=342$ for NTU-Fi).

---

## 2. Phase Sanitization (CFO / SFO Removal)

Raw measured phase contains unknown Carrier/Sampling Frequency Offset (CFO/SFO) and Packet Detection Delay (PDD):

$$\hat{\phi}_k(t) = \phi_k(t) + 2\pi \frac{k \Delta t}{N} + \beta(t) + z_k(t)$$

After unwrapping across subcarriers ($\text{unwrap}(\hat{\phi}_k)$), linear calibration removes the slope and mean offset:

$$\tilde{\phi}_k(t) = \hat{\phi}_k(t) - \frac{\hat{\phi}_K(t) - \hat{\phi}_1(t)}{k_K - k_1} k - \frac{1}{K}\sum_{i=1}^{K} \hat{\phi}_i(t)$$

This is implemented in `src/dsp/csi_filters.py::sanitize_phase`.

---

## 3. Classical Sanitization & Static Clutter Removal

1. **Per-subcarrier static clutter subtraction:**
   $$\bar{X}_{c,t} = X_{c,t} - \frac{1}{T}\sum_{\tau=1}^{T} X_{c,\tau}$$
   Removes the DC component caused by static walls and furniture.
2. **Hampel outlier filter (robust spike rejection):**
   Using local median $m_t$ and scaled Median Absolute Deviation $\sigma_t = 1.4826 \cdot \text{median}(|X_{c,i} - m_t|)$, any sample with $|X_{c,t} - m_t| > n_\sigma \sigma_t$ is replaced by $m_t$.
3. **Zero-phase Butterworth bandpass:**
   Forward-backward IIR filtering (`filtfilt`) gives zero phase distortion while attenuating frequencies outside $[f_{\text{low}}, f_{\text{high}}]$.

---

## 4. Deep Learning Residual Filtering (`ResUNet1D`)

Instead of predicting the clean signal from scratch, the network predicts the **noise/clutter residual**:

$$\hat{Y} = X - f_\theta(X)$$

Why this helps:
- At initialization, $f_\theta(X) \approx 0 \implies \hat{Y} \approx X$ (near-identity mapping).
- Gradients focus directly on isolating noise, burst spikes, and multipath distortion while preserving sharp motion transients via U-Net skip connections.

---

## 5. Hybrid Time + Multi-Resolution STFT Loss

We train with:

$$\mathcal{L}(\hat{Y}, Y) = \lambda_{\text{time}} \mathcal{L}_{1}(\hat{Y}, Y) + \lambda_{\text{stft}} \mathcal{L}_{\text{MR-STFT}}(\hat{Y}, Y)$$

- **Time-domain L1 loss** (less sensitive to outliers/spikes than L2):
  $$\mathcal{L}_1(\hat{Y}, Y) = \frac{1}{CT}\sum_{c,t} |\hat{Y}_{c,t} - Y_{c,t}|$$
- **Multi-Resolution STFT loss** across FFT sizes $N_{\text{fft}} \in \{128, 256, 512\}$ (spectral convergence + log-magnitude L1):
  $$\mathcal{L}_{\text{STFT}}^{(N)}(\hat{Y}, Y) = \frac{\|\, |S_N(Y)| - |S_N(\hat{Y})| \,\|_F}{\| |S_N(Y)| \|_F + \epsilon} + \mathcal{L}_1\big(\log(1+|S_N(\hat{Y})|),\, \log(1+|S_N(Y)|)\big)$$

This jointly preserves **waveform shape** in time and **Doppler / breathing energy** in frequency.

---

## 6. Evaluation Metrics (`src/metrics/signal_metrics.py`)

- **Signal-to-Noise Ratio (dB):**
  $$\text{SNR}(Y, \hat{Y}) = 10 \log_{10}\left(\frac{\mathbb{E}[Y^2]}{\mathbb{E}[(Y - \hat{Y})^2] + \epsilon}\right), \qquad \Delta\text{SNR} = \text{SNR}_{\text{out}} - \text{SNR}_{\text{in}}$$
- **Root Mean Squared Error:**
  $$\text{RMSE} = \sqrt{\frac{1}{CT}\sum_{c,t}(Y_{c,t} - \hat{Y}_{c,t})^2}$$
- **Percent Root-mean-square Difference:**
  $$\text{PRD (\%)} = 100 \cdot \frac{\|Y - \hat{Y}\|_2}{\|Y\|_2 + \epsilon}$$
- **Pearson Correlation:**
  $$r = \frac{\text{Cov}(Y, \hat{Y})}{\sigma_Y \sigma_{\hat{Y}}}$$
