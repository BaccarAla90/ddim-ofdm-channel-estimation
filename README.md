# DDIM-Based Sparse OFDM Channel Estimation

A PyTorch implementation of **Denoising Diffusion Implicit Models (DDIM)** with a **Transformer** denoiser for sparse multipath OFDM channel estimation. Trained purely on frequency-domain channel realizations, the model captures delay-domain sparsity ($L = 6$ active taps) within bounded maximum delay spreads ($M \in \{16, 32\}$) and outperforms classical linear estimators (LS, DFT-LS, and LMMSE).

---

## Overview & Motivation

In $K = 64$ subcarrier OFDM systems, multipath reflections arrive within a maximum delay spread $M$ ($16$ or $32$ taps), while energy is concentrated in only a few dominant propagation paths ($L = 6$ sparse taps):

* **Least Squares (LS):** Raw noisy frequency observation $Y = H + N$ with no cross-subcarrier filtering.
* **DFT-LS:** Projects the channel estimate onto the delay window $0 \dots M-1$, removing out-of-window noise ($l \ge M$) while passing all in-window noise.
* **LMMSE:** Optimal *linear* estimator given the second-order frequency covariance $\mathbf{R}_{HH}$, but unable to exploit tap sparsity—shrinking active echoes while retaining noise in empty delay bins.
* **DDIM Transformer (Ours):** Learns the full non-Gaussian channel prior across subcarriers, performing nonlinear sparse recovery that preserves active echoes while suppressing empty delay slots.

---

## System Model

* **Subcarriers ($K$):** $64$
* **Multipath Sparsity ($L$):** $6$ active complex Rayleigh taps at random integer delays in $[0, M-1]$
* **Maximum Delay Spreads Evaluated:** `max_delay = 16` (`L16` / `M16`) and `max_delay = 32` (`L32` / `M32`)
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

### 2. NMSE Comparison Across Delay Spreads (`max_delay = 16` vs. `max_delay = 32`)
Across both `max_delay = 16` and `max_delay = 32` (each with $L = 6$ sparse taps), the DDIM Transformer consistently outperforms LS, DFT-LS, and LMMSE:

| `max_delay = 16` ($L = 6$ Sparse Taps) | `max_delay = 32` ($L = 6$ Sparse Taps) |
| :---: | :---: |
| ![NMSE Comparison 16](plots/nmse_comparison_L16.png) | ![NMSE Comparison 32](plots/nmse_comparison_L32.png) |

---

## How the Model Denoises

### 1. Nonlinear Sparse Thresholding vs. Linear LMMSE Shrinkage
LMMSE applies a fixed linear slope across all in-window taps—attenuating true echoes and letting empty-bin noise pass through. The DDIM Transformer bends nonlinearly, keeping strong echoes along the $y = x$ line while driving empty noise slots toward zero:

![Shrinkage Curve M32](plots/shrinkage_M32.png)

### 2. Sample Recovery & Reverse Diffusion Trajectory
Comparing recovered frequency and delay profiles on a single test realization (`max_delay = 32`), alongside how the 50-step DDIM loop progressively isolates the 6 active taps:

![4-Panel Recovery](plots/4panel_ddim_dft_L32.png)
![DDIM Trajectory M32](plots/ddim_traj_M32.png)

---

## Interpretability & Full-Window Limit (`M = 32` vs. `M = 64`)

In the frequency domain, restricting echoes to `M < K` induces strong correlation between neighboring subcarriers (**R**<sub>HH</sub> ≠ 2**I**<sub>64</sub>), allowing self-attention layers to learn structured circular diagonal patterns (`M32`). When `M = K = 64` with uniform power across all 64 taps, the frequency covariance collapses to an isotropic identity matrix (**R**<sub>HH</sub> = 2**I**<sub>64</sub>), leaving zero pairwise subcarrier correlation and causing pure frequency-domain attention to stagnate near uniform `1/64` weights:

| Structured Attention (`max_delay = 32`) | Identifiability Limit (`max_delay = 64`) |
| :---: | :---: |
| ![Attention M32](plots/attn_vs_cov_M32.png) | ![Attention M64](plots/attn_vs_cov_M64.png) |

---

## Project Structure

```text
├── config.py          # OFDM, diffusion, and Transformer hyperparameters
├── dataset.py         # Synthetic sparse multipath OFDM channel generator
├── transformer.py     # Multi-head self-attention denoiser with sinusoidal time embeddings
├── diffusion.py       # Variance-preserving noise schedule and deterministic DDIM sampler
├── train.py           # Training loop with AdamW and validation MSE tracking
├── eval.py            # NMSE evaluation across LS, DFT-LS, LMMSE, and DDIM
└── analyse_model.py   # Diagnostic plots (attention maps, trajectories, shrinkage curves)
