import os
import torch
from config import cfg
from diffusion import DDIMDiffusion


def trainer(model, train_loader, device, num_epochs=cfg.num_epochs):
    diffusion = DDIMDiffusion(
        device,
        model,
        T=cfg.T,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for x0 in train_loader:
            x0 = x0.to(device)
            optimizer.zero_grad()
            loss = diffusion.training_loss(x0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{num_epochs} | Train MSE: {avg_loss:.6f}")

    os.makedirs(os.path.dirname(cfg.checkpoint_path), exist_ok=True)
    torch.save(model.state_dict(), cfg.checkpoint_path)
    print(f"Saved weights to {cfg.checkpoint_path}")