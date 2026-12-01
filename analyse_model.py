import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import cfg
from dataset import get_dataloaders
from transformer import Transformer, MultiHeadAttention
from diffusion import DDIMDiffusion
from plots import add_awgn, estimate_channel_covariance, get_lmmse_matrix, lmmse_denoise


@torch.no_grad()
def plot_attention_vs_covariance(model, val_loader, R_hh, device, snr_db=5, save_path="plots/attn_vs_cov.png"):
    """Plot 1: Compare learned 64x64 attention map against true subcarrier covariance |R_HH|."""
    attn_maps = {}

    def hook_fn(name):
        def hook(module, inp, out):
            # MultiHeadAttention returns (final_output, attn_weights)
            if isinstance(out, tuple) and len(out) == 2:
                attn_maps[name] = out[1].detach().cpu()  # (B, heads, 64, 64)
        return hook

    handles = []
    for name, mod in model.named_modules():
        if isinstance(mod, MultiHeadAttention):
            handles.append(mod.register_forward_hook(hook_fn(name)))

    x0 = next(iter(val_loader)).to(device)
    y = add_awgn(x0, snr_db)
    t = torch.full((x0.shape[0],), 100, device=device, dtype=torch.long)
    _ = model(y, t)

    for h in handles:
        h.remove()

    layer_names = list(attn_maps.keys())
    fig, axes = plt.subplots(1, len(layer_names) + 1, figsize=(4.5 * (len(layer_names) + 1), 4))

    # Ground-truth subcarrier correlation |R_HH|
    im0 = axes[0].imshow(R_hh.abs().cpu().numpy(), cmap="viridis", aspect="auto")
    axes[0].set_title(f"True |R_HH| (max_delay={cfg.max_delay})")
    axes[0].set_xlabel("Subcarrier m")
    axes[0].set_ylabel("Subcarrier k")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    # Learned attention map per layer (averaged over batch & heads)
    for idx, name in enumerate(layer_names):
        A = attn_maps[name].mean(dim=(0, 1)).numpy()  # (64, 64)
        im = axes[idx + 1].imshow(A, cmap="viridis", aspect="auto")
        axes[idx + 1].set_title(f"Layer {idx + 1} Attention")
        axes[idx + 1].set_xlabel("Key Subcarrier m")
        plt.colorbar(im, ax=axes[idx + 1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_ddim_trajectory(diffusion, x0_single, snr_db=0, ddim_steps=50, save_path="plots/ddim_trajectory.png"):
    """Plot 2: Watch frequency and delay domain evolve across DDIM reverse iterations."""
    y = add_awgn(x0_single.unsqueeze(0), snr_db)  # (1, 64, 2)
    step_indices = np.linspace(diffusion.T - 1, 0, ddim_steps, dtype=int)
    capture_steps = {0, ddim_steps // 3, (2 * ddim_steps) // 3, ddim_steps - 1}

    x = y.clone()
    snapshots = []

    for i, t_cur in enumerate(step_indices):
        t_tensor = torch.tensor([t_cur], device=x.device, dtype=torch.long)
        eps_pred = diffusion.model(x, t_tensor)
        alpha_bar = diffusion.alpha_bar[t_cur]
        x0_hat = (x - torch.sqrt(1.0 - alpha_bar) * eps_pred) / torch.sqrt(alpha_bar)

        if i in capture_steps:
            snapshots.append((i + 1, t_cur, x0_hat.squeeze(0).cpu()))

        if i < ddim_steps - 1:
            t_next = step_indices[i + 1]
            alpha_bar_next = diffusion.alpha_bar[t_next]
            x = torch.sqrt(alpha_bar_next) * x0_hat + torch.sqrt(1.0 - alpha_bar_next) * eps_pred

    H_true = torch.complex(x0_single[:, 0], x0_single[:, 1]).cpu()
    fig, axes = plt.subplots(2, len(snapshots), figsize=(4.2 * len(snapshots), 6.5))

    for col, (step_num, t_val, x_snap) in enumerate(snapshots):
        H_hat = torch.complex(x_snap[:, 0], x_snap[:, 1])
        h_hat = torch.fft.ifft(H_hat)

        axes[0, col].plot(H_true.real.numpy(), "b-", lw=1.5, label="True H[k]")
        axes[0, col].plot(H_hat.real.numpy(), "g--", lw=1.5, label="Est H_hat[k]")
        axes[0, col].set_title(f"Iter {step_num}/{ddim_steps} (t={t_val})")
        axes[0, col].set_ylabel("Re{H[k]}" if col == 0 else "")
        axes[0, col].grid(alpha=0.3)
        if col == 0:
            axes[0, col].legend(fontsize=8)

        axes[1, col].bar(np.arange(cfg.n_subcarriers), h_hat.abs().numpy(), color="tab:purple")
        axes[1, col].set_title(f"Delay |h_hat[l]| (Iter {step_num})")
        axes[1, col].set_xlabel("Delay Tap l")
        axes[1, col].set_ylabel("|h[l]|" if col == 0 else "")
        axes[1, col].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_shrinkage_curve(diffusion, val_loader, R_hh, device, snr_db=5, save_path="plots/shrinkage_curve.png"):
    """Plot 3: Input |h_noisy| vs Output |h_hat| showing nonlinear thresholding vs linear LMMSE."""
    W_lmmse = get_lmmse_matrix(R_hh, snr_db)
    x0 = next(iter(val_loader)).to(device)
    y = add_awgn(x0, snr_db)

    x_lmmse = lmmse_denoise(y, W_lmmse)
    x_ddim = diffusion.ddim_denoise(y, ddim_steps=cfg.ddim_steps)

    h_true = torch.fft.ifft(torch.complex(x0[..., 0], x0[..., 1]), dim=-1).abs().cpu().numpy().ravel()
    h_in = torch.fft.ifft(torch.complex(y[..., 0], y[..., 1]), dim=-1).abs().cpu().numpy().ravel()
    h_lmmse = torch.fft.ifft(torch.complex(x_lmmse[..., 0], x_lmmse[..., 1]), dim=-1).abs().cpu().numpy().ravel()
    h_ddim = torch.fft.ifft(torch.complex(x_ddim[..., 0], x_ddim[..., 1]), dim=-1).abs().cpu().numpy().ravel()

    active = h_true > 1e-4
    empty = ~active

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, h_out, title in [(axes[0], h_lmmse, "LMMSE (Linear Shrinkage)"), (axes[1], h_ddim, "DDIM Transformer (Nonlinear)")]:
        ax.scatter(h_in[empty], h_out[empty], s=6, alpha=0.35, color="tab:orange", label="Empty noise slots")
        ax.scatter(h_in[active], h_out[active], s=14, alpha=0.8, color="tab:blue", label="6 True active echoes")
        lim = max(h_in.max(), h_out.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.5, label="y = x (No change)")
        ax.set_title(f"{title} @ {snr_db} dB")
        ax.set_xlabel("Noisy Input Tap Magnitude |h_noisy[l]|")
        ax.set_ylabel("Denoised Tap Magnitude |h_hat[l]|")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.plots_dir, exist_ok=True)
    train_loader, val_loader, _ = get_dataloaders()
    R_hh = estimate_channel_covariance(train_loader, device)

    model = Transformer(d_model=cfg.d_model, num_heads=cfg.num_heads, d_ff=cfg.d_ff, num_layers=cfg.num_layers).to(device)
    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    diffusion = DDIMDiffusion(device, model, T=cfg.T, beta_start=cfg.beta_start, beta_end=cfg.beta_end)

    suffix = f"M{cfg.max_delay}" if cfg.random_delays else f"L{cfg.n_taps}"
    plot_attention_vs_covariance(model, val_loader, R_hh, device, save_path=f"{cfg.plots_dir}/attn_vs_cov_{suffix}.png")
    x0_sample = next(iter(val_loader))[0].to(device)
    plot_ddim_trajectory(diffusion, x0_sample, save_path=f"{cfg.plots_dir}/ddim_traj_{suffix}.png")
    plot_shrinkage_curve(diffusion, val_loader, R_hh, device, save_path=f"{cfg.plots_dir}/shrinkage_{suffix}.png")
    print(f"Saved diagnostic plots for {suffix} in {cfg.plots_dir}/")