import torch
import torch.nn.functional as F
import numpy as np
class DDIMDiffusion:
    def __init__(self, device, model, T=1000, beta_start=1e-4, beta_end=0.02):
        self.device = device
        self.model = model
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)

    def training_loss(self, x0, t=None):
        if t is None:
            t = torch.randint(0, self.T, (x0.shape[0],), device=self.device)
        ep = torch.randn_like(x0)
        # (B,) -> (B, 1, 1) to broadcast cleanly over (B, 64, 2)
        alpha_bar_t = self.alpha_bar[t].view(-1, 1, 1)
        x_t = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * ep
        ep_hat = self.model(x_t, t)
        return F.mse_loss(ep_hat, ep)

    # 4. Deterministic DDIM Denoising (Inference)
    @torch.no_grad()
    def ddim_denoise(self, y_noisy, ddim_steps=50):
        B = y_noisy.shape[0]
        p_y = y_noisy.pow(2).mean()
        alpha_bar_est = torch.clamp(1.0 / p_y, 1e-4, 0.9999)
        t_est = torch.argmin(torch.abs(self.alpha_bar - alpha_bar_est)).item()

        margin = 5 # Try e.g. 0, 5, 10, 20
        min_t = 20  # Ensures even very high-SNR inputs run a few steps
        t_start = int(np.clip(t_est + margin, min_t, self.T - 1))

        xt = torch.sqrt(alpha_bar_est) * y_noisy
        steps = min(ddim_steps, t_start + 1)
        timesteps = torch.linspace(t_start, 0, steps, dtype=torch.long, device=self.device)

        for i in range(len(timesteps)):
            t = timesteps[i]
            t_batch = torch.full((B,), t.item(), dtype=torch.long, device=self.device)
            ep_hat = self.model(xt, t_batch)
            x0_hat = (xt - torch.sqrt(1 - self.alpha_bar[t]) * ep_hat) / torch.sqrt(self.alpha_bar[t])
            if i == len(timesteps) - 1:
                return x0_hat
            t_prev = timesteps[i + 1]
            xt = torch.sqrt(self.alpha_bar[t_prev]) * x0_hat + torch.sqrt(1 - self.alpha_bar[t_prev]) * ep_hat
        return xt

