import os
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import cfg
from dataset import get_dataloaders
from transformer import Transformer
from diffusion import DDIMDiffusion

DFT_TAPS = cfg.max_delay if getattr(cfg, "random_delays", False) else cfg.n_taps


def add_awgn(x0, snr_db):
    noise_std = (10.0 ** (-snr_db / 10.0)) ** 0.5
    return x0 + noise_std * torch.randn_like(x0)


def dft_ls_denoise(y_noisy, num_taps=DFT_TAPS):
    Y = torch.complex(y_noisy[..., 0], y_noisy[..., 1])
    h_hat = torch.fft.ifft(Y, dim=-1)
    h_hat[..., num_taps:] = 0
    H_hat = torch.fft.fft(h_hat, dim=-1)
    return torch.stack([H_hat.real, H_hat.imag], dim=-1)


@torch.no_grad()
def estimate_channel_covariance(train_loader, device):
    """Estimate full-band channel covariance R_HH = E[H H^H] from the training set."""
    K = cfg.n_subcarriers
    R_hh = torch.zeros((K, K), dtype=torch.complex128, device=device)
    n_samples = 0

    for x0 in train_loader:
        x0 = x0.to(device)
        H = torch.complex(x0[..., 0], x0[..., 1]).to(torch.complex128)
        R_hh += H.T @ H.conj()
        n_samples += H.shape[0]

    return (R_hh / n_samples).to(torch.complex64)


def get_lmmse_matrix(R_hh, snr_db):
    """Full-band LMMSE filter W = R_HH (R_HH + sigma_c^2 I)^(-1)."""
    K = R_hh.shape[0]
    sigma_c2 = 2.0 * (10.0 ** (-snr_db / 10.0))
    eye = torch.eye(K, dtype=R_hh.dtype, device=R_hh.device)
    W = torch.linalg.solve(R_hh + sigma_c2 * eye, R_hh.conj().T).conj().T
    return W


def lmmse_denoise(y_noisy, W):
    Y = torch.complex(y_noisy[..., 0], y_noisy[..., 1])
    H_hat = (W @ Y.T).T
    return torch.stack([H_hat.real, H_hat.imag], dim=-1)


def get_available_device():
    available_devices = []
    if torch.cuda.is_available():
        available_devices.extend([f"cuda:{i}" for i in range(torch.cuda.device_count())])
    return random.choice(available_devices) if available_devices else "cpu"


@torch.no_grad()
def evaluate_full_testset(diffusion, val_loader, R_hh, device, snr_list=cfg.snr_list, ddim_steps=cfg.ddim_steps):
    """Part 1: Full test-set NMSE comparison between LS, DFT-LS, LMMSE, DDIM, and DDIM + DFT-LS."""
    header = (
        f"\n{'SNR':>5} | {'LS':>7} | {'DFT-LS':>8} | {'LMMSE':>8} | "
        f"{'DDIM':>8} | {'DDIM+DFT':>9} | {'DDIM-LMMSE':>10} | {'(D+DFT)-LMMSE':>13}"
    )
    print(header)
    print("-" * len(header.strip()))

    results = {"snr": [], "ls": [], "dft_ls": [], "lmmse": [], "ddim": [], "ddim_dft": []}

    for snr_db in snr_list:
        W_lmmse = get_lmmse_matrix(R_hh, snr_db)
        sig_pow = err_ls = err_dft = err_lmmse = err_ddim = err_ddim_dft = 0.0

        for x0 in val_loader:
            x0 = x0.to(device)
            y = add_awgn(x0, snr_db)

            x_dft = dft_ls_denoise(y, num_taps=DFT_TAPS)
            x_lmmse = lmmse_denoise(y, W_lmmse)
            x_ddim = diffusion.ddim_denoise(y, ddim_steps=ddim_steps)
            x_ddim_dft = dft_ls_denoise(x_ddim, num_taps=DFT_TAPS)

            sig_pow += torch.sum(x0 ** 2).item()
            err_ls += torch.sum((y - x0) ** 2).item()
            err_dft += torch.sum((x_dft - x0) ** 2).item()
            err_lmmse += torch.sum((x_lmmse - x0) ** 2).item()
            err_ddim += torch.sum((x_ddim - x0) ** 2).item()
            err_ddim_dft += torch.sum((x_ddim_dft - x0) ** 2).item()

        nmse_ls = 10.0 * np.log10(err_ls / sig_pow)
        nmse_dft = 10.0 * np.log10(err_dft / sig_pow)
        nmse_lmmse = 10.0 * np.log10(err_lmmse / sig_pow)
        nmse_ddim = 10.0 * np.log10(err_ddim / sig_pow)
        nmse_ddim_dft = 10.0 * np.log10(err_ddim_dft / sig_pow)

        gap_ddim = nmse_ddim - nmse_lmmse
        gap_ddim_dft = nmse_ddim_dft - nmse_lmmse

        results["snr"].append(snr_db)
        results["ls"].append(nmse_ls)
        results["dft_ls"].append(nmse_dft)
        results["lmmse"].append(nmse_lmmse)
        results["ddim"].append(nmse_ddim)
        results["ddim_dft"].append(nmse_ddim_dft)

        print(
            f"{snr_db:>5d} | {nmse_ls:>7.2f} | {nmse_dft:>8.2f} | {nmse_lmmse:>8.2f} | "
            f"{nmse_ddim:>8.2f} | {nmse_ddim_dft:>9.2f} | {gap_ddim:>+10.2f} | {gap_ddim_dft:>+13.2f}"
        )

    return results


def save_comparison_plot(results, save_path):
    """Single-plot NMSE vs. SNR comparison across DFT-LS, LMMSE, DDIM, and DDIM + DFT-LS."""
    snr = results["snr"]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(snr, results["ls"], "k:", lw=1.5, alpha=0.5, label="Noisy LS")
    ax.plot(snr, results["dft_ls"], "b-s", lw=2, markersize=6, label=f"DFT-LS (Window L={DFT_TAPS})")
    ax.plot(snr, results["lmmse"], "m-D", lw=2, markersize=6, label="LMMSE")
    ax.plot(snr, results["ddim"], "r--^", lw=2, markersize=6, label="DDIM Transformer")
    ax.plot(snr, results["ddim_dft"], "g-o", lw=2, markersize=6, label=f"DDIM + DFT-LS (L={DFT_TAPS})")

    ax.set_title(f"NMSE vs. SNR Comparison (K={cfg.n_subcarriers}, Window L={DFT_TAPS})")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("NMSE (dB)")
    ax.set_xticks(snr)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_4panel_figure(x0, y, x_hat, method_name, snr_db, save_path):
    """Part 2: 4-panel Frequency <-> Delay diagnostic for a given denoiser."""
    L = DFT_TAPS
    K = cfg.n_subcarriers

    H_true = torch.complex(x0[:, 0], x0[:, 1]).cpu()
    Y_noisy = torch.complex(y[:, 0], y[:, 1]).cpu()
    H_hat = torch.complex(x_hat[:, 0], x_hat[:, 1]).cpu()

    h_noisy = torch.fft.ifft(Y_noisy)
    h_hat = torch.fft.ifft(H_hat)

    nmse_db = 10.0 * torch.log10(torch.sum((x_hat - x0) ** 2) / torch.sum(x0 ** 2)).item()
    k = np.arange(K)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # 1. Frequency: Noisy Input
    axes[0, 0].plot(k, H_true.real.numpy(), "b-", lw=2, label="True H[k]")
    axes[0, 0].plot(k, Y_noisy.real.numpy(), "r-", alpha=0.6, label="Noisy LS Y[k]")
    axes[0, 0].set_title(f"1. Frequency Domain: Noisy Input Y[k] (SNR = {snr_db} dB)")
    axes[0, 0].set_xlabel("Subcarrier k")
    axes[0, 0].set_ylabel("Re{H[k]}")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    h_true = torch.fft.ifft(H_true)
    win_idx = k[:L]
    active_mask = h_true.abs().numpy()[:L] > 1e-4  # The 6 true echoes
    empty_mask = ~active_mask  # The 26 empty window slots

    # 2. Delay: Noisy Input after IFFT
    axes[0, 1].bar(win_idx[active_mask], h_noisy.abs().numpy()[:L][active_mask], color="tab:blue",
                   label=f"6 True echoes + noise")
    axes[0, 1].bar(win_idx[empty_mask], h_noisy.abs().numpy()[:L][empty_mask], color="tab:orange", alpha=0.85,
                   label=f"{L - cfg.n_taps} Empty window slots (noise)")
    axes[0, 1].bar(k[L:], h_noisy.abs().numpy()[L:], color="tab:red", alpha=0.8,
                   label=f"Taps {L}..{K - 1} (Out-of-window noise)")
    axes[0, 1].axvline(L - 0.5, color="k", ls="--")
    axes[0, 1].set_title("2. Delay Domain Before Denoising: IFFT(Y[k])")
    axes[0, 1].set_xlabel("Delay Tap l")
    axes[0, 1].set_ylabel("Magnitude |h[l]|")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. Delay: After Denoising
    axes[1, 1].bar(win_idx[active_mask], h_hat.abs().numpy()[:L][active_mask], color="tab:blue",
                   label="6 True echoes (recovered)")
    axes[1, 1].bar(win_idx[empty_mask], h_hat.abs().numpy()[:L][empty_mask], color="tab:orange", alpha=0.85,
                   label="Empty window slots (residual noise)")
    axes[1, 1].bar(k[L:], h_hat.abs().numpy()[L:], color="tab:red", alpha=0.8, label="Out-of-window (residual noise)")
    axes[1, 1].axvline(L - 0.5, color="k", ls="--")
    axes[1, 1].set_ylim(axes[0, 1].get_ylim())
    axes[1, 1].set_title(f"3. Delay Domain After {method_name}: IFFT(H_hat[k])")
    axes[1, 1].set_xlabel("Delay Tap l")
    axes[1, 1].set_ylabel("Magnitude |h_hat[l]|")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # 4. Frequency: Denoised Output
    axes[1, 0].plot(k, H_true.real.numpy(), "b-", lw=2, label="True H[k]")
    axes[1, 0].plot(k, Y_noisy.real.numpy(), "r-", alpha=0.2, label="Original Noisy Y[k]")
    axes[1, 0].plot(k, H_hat.real.numpy(), "g--", lw=2, label=f"{method_name} (NMSE: {nmse_db:.2f} dB)")
    axes[1, 0].set_title(f"4. Frequency Domain Output: {method_name}")
    axes[1, 0].set_xlabel("Subcarrier k")
    axes[1, 0].set_ylabel("Re{H[k]}")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    fig.suptitle(f"{method_name} — Frequency & Delay Domain Breakdown (K={K}, L={L})", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def main():
    torch.manual_seed(cfg.seed)
    device = get_available_device()
    print("device", device)

    os.makedirs(cfg.plots_dir, exist_ok=True)

    train_loader, val_loader, _ = get_dataloaders()
    R_hh = estimate_channel_covariance(train_loader, device)

    model = Transformer(
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        num_layers=cfg.num_layers,
    ).to(device)
    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    diffusion = DDIMDiffusion(
        device,
        model,
        T=cfg.T,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
    )

    # 1. Full test-set NMSE table + single comparison figure
    results = evaluate_full_testset(diffusion, val_loader, R_hh, device)
    comp_plot_path = os.path.join(cfg.plots_dir, f"nmse_comparison_L{DFT_TAPS}.png")
    save_comparison_plot(results, comp_plot_path)

    # 2. Matching 4-panel figures for all four approaches
    snr_db = cfg.plot_snr_db
    W_lmmse = get_lmmse_matrix(R_hh, snr_db)

    x0_batch = next(iter(val_loader)).to(device)
    y_batch = add_awgn(x0_batch, snr_db)

    x_dft_batch = dft_ls_denoise(y_batch, num_taps=DFT_TAPS)
    x_lmmse_batch = lmmse_denoise(y_batch, W_lmmse)
    x_ddim_batch = diffusion.ddim_denoise(y_batch, ddim_steps=cfg.ddim_steps)
    x_ddim_dft_batch = dft_ls_denoise(x_ddim_batch, num_taps=DFT_TAPS)

    dft_plot_path = os.path.join(cfg.plots_dir, f"4panel_dft_ls_L{DFT_TAPS}.png")
    lmmse_plot_path = os.path.join(cfg.plots_dir, f"4panel_lmmse_L{DFT_TAPS}.png")
    ddim_plot_path = os.path.join(cfg.plots_dir, f"4panel_ddim_L{DFT_TAPS}.png")
    ddim_dft_plot_path = os.path.join(cfg.plots_dir, f"4panel_ddim_dft_L{DFT_TAPS}.png")

    save_4panel_figure(x0_batch[0], y_batch[0], x_dft_batch[0], f"DFT-LS (Window L={DFT_TAPS})", snr_db, dft_plot_path)
    save_4panel_figure(x0_batch[0], y_batch[0], x_lmmse_batch[0], "LMMSE", snr_db, lmmse_plot_path)
    save_4panel_figure(x0_batch[0], y_batch[0], x_ddim_batch[0], "DDIM", snr_db, ddim_plot_path)
    save_4panel_figure(x0_batch[0], y_batch[0], x_ddim_dft_batch[0], f"DDIM + DFT-LS (L={DFT_TAPS})", snr_db, ddim_dft_plot_path)

    print(
        f"\nSaved:\n  - {comp_plot_path}\n  - {dft_plot_path}\n"
        f"  - {lmmse_plot_path}\n  - {ddim_plot_path}\n  - {ddim_dft_plot_path}"
    )


if __name__ == "__main__":
    main()
