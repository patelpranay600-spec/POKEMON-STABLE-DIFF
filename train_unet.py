import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# --- Model Building Blocks ---
class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb)

class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_c)
        self.norm2 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class CrossAttention(nn.Module):
    def __init__(self, dim, ctx_dim=512, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(ctx_dim, dim, bias=False)
        self.to_v = nn.Linear(ctx_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        b, c, h, w = x.shape
        x_in = self.norm(x.flatten(2).transpose(1, 2))
        q = self.to_q(x_in).view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        k = self.to_k(ctx).view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        v = self.to_v(ctx).view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(b, -1, c)
        return x + self.to_out(out).transpose(1, 2).view(b, c, h, w)

class MiniUNet(nn.Module):
    def __init__(self, in_c=4, base_c=128, time_dim=256):
        super().__init__()
        self.time_emb = TimeEmb(time_dim)
        self.in_conv = nn.Conv2d(in_c, base_c, 3, padding=1)

        # Down
        self.d1 = ResBlock(base_c, base_c, time_dim)
        self.down1 = nn.Conv2d(base_c, base_c * 2, 3, stride=2, padding=1)          # 32 -> 16
        self.d2 = ResBlock(base_c * 2, base_c * 2, time_dim)
        self.attn_d2 = CrossAttention(base_c * 2)
        self.down2 = nn.Conv2d(base_c * 2, base_c * 4, 3, stride=2, padding=1)      # 16 -> 8
        self.d3 = ResBlock(base_c * 4, base_c * 4, time_dim)
        self.attn_d3 = CrossAttention(base_c * 4)

        # Bottleneck
        self.mid1 = ResBlock(base_c * 4, base_c * 4, time_dim)
        self.mid_attn = CrossAttention(base_c * 4)
        self.mid2 = ResBlock(base_c * 4, base_c * 4, time_dim)

        # Up
        self.up2 = nn.ConvTranspose2d(base_c * 4, base_c * 2, 4, stride=2, padding=1) # 8 -> 16
        self.u2 = ResBlock(base_c * 4, base_c * 2, time_dim)
        self.attn_u2 = CrossAttention(base_c * 2)
        self.up1 = nn.ConvTranspose2d(base_c * 2, base_c, 4, stride=2, padding=1)     # 16 -> 32
        self.u1 = ResBlock(base_c * 2, base_c, time_dim)

        self.out_norm = nn.GroupNorm(8, base_c)
        self.out_conv = nn.Conv2d(base_c, in_c, 3, padding=1)

    def forward(self, x, t, ctx):
        t_emb = self.time_emb(t)
        h0 = self.in_conv(x)

        h1 = self.d1(h0, t_emb)
        h2 = self.attn_d2(self.d2(self.down1(h1), t_emb), ctx)
        h3 = self.attn_d3(self.d3(self.down2(h2), t_emb), ctx)

        m = self.mid2(self.mid_attn(self.mid1(h3, t_emb), ctx), t_emb)

        u2 = self.attn_u2(self.u2(torch.cat([self.up2(m), h2], dim=1), t_emb), ctx)
        u1 = self.u1(torch.cat([self.up1(u2), h1], dim=1), t_emb)
        return self.out_conv(F.silu(self.out_norm(u1)))

# --- Training Loop ---
def train():
    device = "cuda"
    data = torch.load("pokemon_cache.pt")
    loader = DataLoader(TensorDataset(data["latents"], data["embeds"]), batch_size=32, shuffle=True, drop_last=True)

    model = MiniUNet().to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

    # Scaled linear beta schedule (matches Stable Diffusion)
    steps = 1000
    betas = torch.linspace(0.00085**0.5, 0.012**0.5, steps, device=device) ** 2
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    epochs = 300
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x0, ctx in loader:
            x0, ctx = x0.to(device, dtype=torch.bfloat16), ctx.to(device, dtype=torch.bfloat16)
            t = torch.randint(0, steps, (x0.size(0),), device=device)
            noise = torch.randn_like(x0)

            sqrt_a = alpha_bar[t].sqrt()[:, None, None, None].to(torch.bfloat16)
            sqrt_1ma = (1.0 - alpha_bar[t]).sqrt()[:, None, None, None].to(torch.bfloat16)
            x_noisy = sqrt_a * x0 + sqrt_1ma * noise

            # 10% unconditional dropout for Classifier-Free Guidance
            drop = (torch.rand(x0.size(0), 1, 1, device=device) < 0.1).to(torch.bfloat16)
            ctx_in = ctx * (1.0 - drop)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x_noisy, t, ctx_in)
                loss = F.mse_loss(pred, noise)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # EMA update (0.995 decay)
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p, 0.005)

            total_loss += loss.item()

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs} | Loss: {total_loss / len(loader):.4f}")
            torch.save(ema_model.state_dict(), "mini_sd_pokemon_ema.pt")

if __name__ == "__main__":
    train()