import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from config import cfg


def generate_ofdm_channels(
    save_path=cfg.data_path,
    num_samples=cfg.num_samples,
    num_subcarriers=cfg.n_subcarriers,
    num_taps=cfg.n_taps,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    # Exponential Power Delay Profile (early echoes stronger than late echoes)
    pdp = np.exp(-np.arange(num_taps) / 2.0)
    pdp /= np.sum(pdp)

    # Complex Gaussian multipath taps -> frequency response via FFT
    std = np.sqrt(pdp / 2.0)
    h_time = (rng.standard_normal((num_samples, num_taps)) + 1j * rng.standard_normal((num_samples, num_taps))) * std
    H = np.fft.fft(h_time, n=num_subcarriers, axis=1)
    np.save(save_path, H)
    print(f"Generated and saved {H.shape[0]} fixed-tap channels to {save_path}")


def generate_random_delay_channels(
    save_path=cfg.data_path,
    num_samples=cfg.num_samples,
    num_subcarriers=cfg.n_subcarriers,
    num_taps=cfg.n_taps,
    max_delay=cfg.max_delay,
    pdp_decay=cfg.pdp_decay,
    seed=cfg.seed,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Pick `num_taps` unique random delay slots per sample inside [0, max_delay - 1]
    rand_scores = rng.random((num_samples, max_delay))
    active_idx = np.argpartition(rand_scores, -num_taps, axis=1)[:, -num_taps:]  # (N, num_taps)

    # 2. Power weights for the active taps (sum to 1.0 per sample)
    if pdp_decay > 0.0:
        w = np.exp(-pdp_decay * active_idx.astype(np.float64))
        w = w / w.sum(axis=1, keepdims=True)
    else:
        w = np.full((num_samples, num_taps), 1.0 / num_taps, dtype=np.float64)

    # 3. Complex Gaussian gains for the active taps (matches generate_ofdm_channels power convention)
    std = np.sqrt(w / 2.0)
    h_active = (rng.standard_normal((num_samples, num_taps)) + 1j * rng.standard_normal((num_samples, num_taps))) * std

    # 4. Place the active taps into full length-K delay vectors (all other slots remain 0)
    h = np.zeros((num_samples, num_subcarriers), dtype=np.complex128)
    rows = np.arange(num_samples)[:, None]
    h[rows, active_idx] = h_active

    # 5. Delay -> Frequency via FFT and save complex H (same format as generate_ofdm_channels)
    H = np.fft.fft(h, axis=-1)
    np.save(save_path, H)
    print(f"Generated and saved {H.shape[0]} random-delay channels (L={num_taps} in 0..{max_delay-1}) to {save_path}")


class OFDMChannelDataset(Dataset):
    def __init__(self, file_path=cfg.data_path):
        if cfg.random_delays:
            generate_random_delay_channels(save_path=file_path)
        else:
            generate_ofdm_channels(save_path=file_path)

        H = np.load(file_path)
        data = np.stack([H.real, H.imag], axis=-1)
        data = torch.tensor(data, dtype=torch.float32)

        # Normalize to unit variance so x0 matches DDIM's N(0, 1) noise scale
        self.scale = data.std().item()
        self.data = data / self.scale

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]  # shape: (n_subcarriers, 2), dtype: float32


def get_dataloaders(file_path=cfg.data_path, batch_size=cfg.batch_size):
    dataset = OFDMChannelDataset(file_path)
    train_size = int(cfg.train_split * len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, dataset.scale