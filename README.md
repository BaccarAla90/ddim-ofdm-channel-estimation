# DDIM-Based Sparse OFDM Channel Estimation

A PyTorch implementation of **Denoising Diffusion Implicit Models (DDIM)** with a **Transformer** denoiser for sparse multipath OFDM channel estimation. Trained purely on frequency-domain channel realizations, the model captures delay-domain sparsity ($L = 6$ active taps) within a bounded maximum delay spread ($M \in \{16, 32\}$) and outperforms classical linear estimators (LS, DFT-LS, and LMMSE).

## System Model

* **Subcarriers ($K$):** $64$
* **Multipath Sparsity ($L$):** $6$ active complex Rayleigh taps at random integer delays
* **Maximum Delay Spread ($M$):** `max_delay = 16` and `max_delay = 32`
* **Observation Model:** Frequency-domain AWGN channel $Y = H + N$
* **Diffusion Schedule:** Variance-preserving forward process ($T = 1000$) with deterministic 50-step DDIM reverse sampling

---

## System Model

* **Subcarriers ($K$):** $64$
* **Sparse Multipath Regime (`M16`, `M32`):** $L = 6$ active complex Rayleigh taps at random integer delays in $[0, M-1]$
* **Dense Multipath Sanity Check (`L32`):** Contiguous Rayleigh taps across $[0, 31]$ (where linear LMMSE is theoretically optimal)
* **Observation Model:** Frequency-domain AWGN channel $Y = H + N$
* **Diffusion Schedule:** Variance-preserving forward schedule ($T = 1000$) with deterministic 50-step DDIM reverse sampling

---

## Benchmark Results

### 1. Sparse Multipath (`max_delay = 32`, $L = 6$ Active Taps)

| SNR (dB) | LS (dB) | DFT-LS (dB) | LMMSE (dB) | DDIM (Ours) (dB) | Gain vs. LMMSE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **-10** | 9.97 | 6.97 | -1.21 | **-2.46** | **+1.25 dB** |
| **-5** | 4.96 | 1.96 | -2.69 | **-4.51** | **+1.82 dB** |
| **0** | -0.03 | -3.04 | -5.21 | **-7.43** | **+2.22 dB** |
| **5** | -5.04 | -8.04 | -8.76 | **-11.00** | **+2.24 dB** |
| **10** | -10.04 | -13.04 | -13.10 | **-14.94** | **+1.84 dB** |

![NMSE Comparison M32](plots/nmse_comparison_M32.png)

### 2. Tighter Delay Spread (`M16`) & Dense Channel Sanity Check (`L32`)
Across a tighter sparse delay window (`M16`), DDIM maintains a consistent gain over LMMSE. On a fully dense channel (`L32`) where every tap in $[0, 31]$ is active, DDIM matches optimal LMMSE without degradation:

| Sparse Regime (`M16`) | Dense Regime (`L32` — LMMSE Optimal) |
| :---: | :---: |
| ![NMSE M16](plots/nmse_comparison_M16.png) | ![NMSE L32](plots/nmse_comparison_L32.png) |

---

## How the Model Denoises

### 1. Nonlinear Sparse Thresholding vs. Linear LMMSE Shrinkage
LMMSE applies a fixed linear slope across all in-window taps—attenuating true echoes and letting empty-bin noise pass through. The DDIM Transformer bends nonlinearly, keeping strong echoes along the $y = x$ line while driving empty noise slots toward zero:

![Shrinkage Curve M32](plots/shrinkage_M32.png)

### 2. Sample Recovery & Reverse Diffusion Trajectory
Comparing recovered frequency and delay profiles on a single test realization (`M32`), alongside how the 50-step DDIM loop progressively isolates the 6 active taps:

![4-Panel Recovery M32](plots/4panel_ddim_dft_M32.png)
![DDIM Trajectory M32](plots/ddim_traj_M32.jpg)

---

## Interpretability & Full-Window Limit (`M = 32` vs. `M = 64`)

In the frequency domain, restricting echoes to $M < K$ induces strong correlation between neighboring subcarriers ($\mathbf{R}_{HH} \neq 2\mathbf{I}_{64}$), allowing self-attention layers to learn structured circular diagonal patterns (`M32`). When $M = K = 64$ with uniform power across all 64 taps, the frequency covariance collapses to an isotropic identity matrix ($\mathbf{R}_{HH} = 2\mathbf{I}_{64}$), leaving zero pairwise subcarrier correlation and causing pure frequency-domain attention to stagnate near uniform `1/64` weights:

| Structured Attention (`max_delay = 32`) | Identifiability Limit (`max_delay = 64`) |
| :---: | :---: |
| ![Attention M32](plots/attn_vs_cov_M32.png) | ![Attention M64](plots/attn_vs_cov_M64.png) |

---

## Project Structure

```text
├── config.py          # OFDM, diffusion, and Transformer hyperparameters
├── dataset.py         # Synthetic sparse & dense multipath OFDM channel generator
├── transformer.py     # Multi-head self-attention denoiser with sinusoidal time embeddings
├── diffusion.py       # Variance-preserving noise schedule and deterministic DDIM sampler
├── train.py           # Training loop with AdamW and validation MSE tracking
├── eval.py            # NMSE evaluation across LS, DFT-LS, LMMSE, and DDIM
└── analyse_model.py   # Diagnostic plots (attention maps, trajectories, shrinkage curves)
