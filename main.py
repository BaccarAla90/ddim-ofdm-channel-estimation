import random
import torch
from config import cfg
from dataset import get_dataloaders
from transformer import Transformer
from diffusion import DDIMDiffusion
from trainer import trainer


def compute_nmse_db(x_hat, x_true):
    nmse = torch.sum((x_hat - x_true) ** 2) / torch.sum(x_true ** 2)
    return 10.0 * torch.log10(nmse).item()


def get_available_device():
    available_devices = []
    if torch.cuda.is_available():
        available_devices.extend([f"cuda:{i}" for i in range(torch.cuda.device_count())])
    return random.choice(available_devices) if available_devices else "cpu"


def main():
    torch.manual_seed(cfg.seed)
    device = get_available_device()
    print("device:", device)
    print('n_taps',cfg.n_taps)
    # 1. Load dataset
    train_loader, val_loader, _ = get_dataloaders()
    print("Number of batches in training set:", len(train_loader))

    # 2. Train Transformer + DDIMDiffusion
    model = Transformer(
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        num_layers=cfg.num_layers,
    ).to(device)
    trainer(model, train_loader, device, num_epochs=cfg.num_epochs)

    # 3. Load saved weights for quick validation check
    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    diffusion = DDIMDiffusion(
        device,
        model,
        T=cfg.T,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
    )

    x0_val = next(iter(val_loader)).to(device)
    snr_db = 10.0
    noise_std = (10.0 ** (-snr_db / 10.0)) ** 0.5
    y_noisy = x0_val + noise_std * torch.randn_like(x0_val)

    x0_hat = diffusion.ddim_denoise(y_noisy, ddim_steps=cfg.ddim_steps)

    print(f"\n--- {snr_db:.0f} dB SNR Inference Check ---")
    print(f"Noisy LS Baseline NMSE : {compute_nmse_db(y_noisy, x0_val):.2f} dB")
    print(f"DDIM Denoised NMSE     : {compute_nmse_db(x0_hat, x0_val):.2f} dB")


if __name__ == "__main__":
    main()