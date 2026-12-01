from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:

    # --- Reproducibility ---
    seed: int = 42

    # --- OFDM & Channel ---
    n_subcarriers: int = 64
    n_taps: int = 6
    random_delays: bool = True   # False = original fixed taps (0..5), True = random sparse delays
    max_delay: int =16          # Allowed delay window when random_delays=True (e.g., 32 or 64)
    pdp_decay: float = 0.0       # 0.0 = equal power per active tap; >0 = exponential decay
    num_samples: int = 200000
    train_split: float = 0.9
    batch_size: int = 128

    # --- Transformer ---
    d_model: int = 128
    num_heads: int = 4
    d_ff: int = 512
    num_layers: int = 4

    # --- Diffusion & DDIM ---
    T: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    ddim_steps: int = 50

    # --- Training ---
    num_epochs: int = 50
    lr: float = 3e-4
    # --- Evaluation ---
    snr_list: Tuple[int, ...] = (-10, -5, 0, 5, 10)
    plot_snr_db: int = 0

    # --- Auto-computed Paths & Cutoff ---
    dft_taps: int = field(init=False)
    data_path: str = field(init=False)
    checkpoint_path: str = field(init=False)
    plots_dir: str = "plots"

    def __post_init__(self):
        if self.random_delays:
            suffix = f"_randM{self.max_delay}"
            self.dft_taps = self.max_delay
        else:
            suffix = ""
            self.dft_taps = self.n_taps

        self.data_path = (
            f"data/channels_K{self.n_subcarriers}_L{self.n_taps}{suffix}.npy"
        )
        self.checkpoint_path = (
            f"checkpoints/ddim_K{self.n_subcarriers}_L{self.n_taps}{suffix}.pt"
        )


cfg = Config()