import copy
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torchvision.utils import save_image
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel

DEVICE = "cuda"
VAE_SCALE = 0.18215
SAMPLE_PROMPTS = [
    "a drawing of a blue water dragon pokemon with big eyes",
    "a cartoon of a cute yellow electric mouse pokemon",
    "a drawing of a red fire lizard pokemon with a flame on its tail",
    "a cartoon of a green grass turtle pokemon",
]

# --- V2 Building Blocks ---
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
        return self.mlp(emb.to(self.mlp[0].weight.dtype))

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

class Attention(nn.Module):
    def __init__(self, dim, ctx_dim=None, heads=8):
        super().__init__()
        self.heads = heads
        ctx_dim = ctx_dim or dim
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(ctx_dim, dim, bias=False)
        self.to_v = nn.Linear(ctx_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        b, n, c = x.shape
        q = self.to_q(x).view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        k = self.to_k(ctx).view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        v = self.to_v(ctx).view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).contiguous().view(b, n, c))

class SpatialTransformer(nn.Module):
    """Self-Attention -> Cross-Attention -> FFN (matches Stable Diffusion's block)."""
    def __init__(self, dim, ctx_dim=512, heads=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = Attention(dim, heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = Attention(dim, ctx_dim=ctx_dim, heads=heads)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x, ctx):
        b, c, h, w = x.shape
        x_flat = x.flatten(2).transpose(1, 2)
        x_flat = x_flat + self.self_attn(self.norm1(x_flat))
        x_flat = x_flat + self.cross_attn(self.norm2(x_flat), ctx)
        x_flat = x_flat + self.ffn(self.norm3(x_flat))
        return x_flat.transpose(1, 2).view(b, c, h, w)

class MiniUNetV2(nn.Module):
    def __init__(self, in_c=4, base_c=128, time_dim=256):
        super().__init__()
        self.time_emb = TimeEmb(time_dim)
        self.in_conv = nn.Conv2d(in_c, base_c, 3, padding=1)

        # Down
        self.d1 = ResBlock(base_c, base_c, time_dim)
        self.down1 = nn.Conv2d(base_c, base_c * 2, 3, stride=2, padding=1)           # 32 -> 16
        self.d2 = ResBlock(base_c * 2, base_c * 2, time_dim)
        self.attn_d2 = SpatialTransformer(base_c * 2)
        self.down2 = nn.Conv2d(base_c * 2, base_c * 4, 3, stride=2, padding=1)       # 16 -> 8
        self.d3 = ResBlock(base_c * 4, base_c * 4, time_dim)
        self.attn_d3 = SpatialTransformer(base_c * 4)

        # Bottleneck
        self.mid1 = ResBlock(base_c * 4, base_c * 4, time_dim)
        self.mid_attn = SpatialTransformer(base_c * 4)
        self.mid2 = ResBlock(base_c * 4, base_c * 4, time_dim)

        # Up
        self.up2 = nn.ConvTranspose2d(base_c * 4, base_c * 2, 4, stride=2, padding=1) # 8 -> 16
        self.u2 = ResBlock(base_c * 4, base_c * 2, time_dim)
        self.attn_u2 = SpatialTransformer(base_c * 2)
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

# --- Live Sample Grid Helper ---
@torch.no_grad()
def save_sample_grid(ema_model, vae, sample_cond, alpha_bar, epoch, cfg_scale=5.5, ddim_steps=50):
    ema_model.eval()
    n = sample_cond.size(0)
    uncond = torch.zeros_like(sample_cond)
    times = torch.linspace(999, 0, ddim_steps, dtype=torch.long, device=DEVICE)

    gen = torch.Generator(device=DEVICE).manual_seed(42)
    x = torch.randn(n, 4, 32, 32, device=DEVICE, dtype=torch.bfloat16, generator=gen)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(ddim_steps):
            t = times[i].repeat(n)
            t_prev = times[i + 1] if i + 1 < ddim_steps else torch.tensor(-1, device=DEVICE)

            eps_cond = ema_model(x, t, sample_cond)
            eps_uncond = ema_model(x, t, uncond)
            eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            a_t = alpha_bar[t[0]].to(torch.bfloat16)
            a_prev = alpha_bar[t_prev].to(torch.bfloat16) if t_prev >= 0 else torch.tensor(1.0, device=DEVICE, dtype=torch.bfloat16)

            x0_pred = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            x = a_prev.sqrt() * x0_pred + (1 - a_prev).sqrt() * eps

        # Move VAE to GPU only for decoding, then back to CPU
        vae.to(DEVICE)
        imgs = vae.decode(x / VAE_SCALE).sample
        vae.to("cpu")

    imgs = (imgs.float().clamp(-1, 1) + 1) / 2
    save_image(imgs, f"samples/epoch_{epoch:04d}.png", nrow=2)
    torch.cuda.empty_cache()

# --- Training Loop ---
def train():
    os.makedirs("samples", exist_ok=True)
    data = torch.load("pokemon_cache.pt")
    loader = DataLoader(TensorDataset(data["latents"], data["embeds"]), batch_size=32, shuffle=True, drop_last=True)

    # Pre-encode the 4 fixed sample prompts once, then free CLIP from VRAM
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.bfloat16).to(DEVICE).eval()
    with torch.no_grad():
        tokens = tokenizer(SAMPLE_PROMPTS, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(DEVICE)
        sample_cond = text_encoder(**tokens).last_hidden_state
    del text_encoder, tokenizer
    torch.cuda.empty_cache()

    # Keep VAE on CPU until sampling epochs
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.bfloat16).eval()

    model = MiniUNetV2().to(DEVICE)
    ema_model = copy.deepcopy(model).eval()

    epochs = 800
    total_steps = epochs * len(loader)
    warmup_steps = 500
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    steps = 1000
    betas = torch.linspace(0.00085**0.5, 0.012**0.5, steps, device=DEVICE) ** 2
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x0, ctx in loader:
            x0, ctx = x0.to(DEVICE, dtype=torch.bfloat16), ctx.to(DEVICE, dtype=torch.bfloat16)
            t = torch.randint(0, steps, (x0.size(0),), device=DEVICE)
            noise = torch.randn_like(x0)

            sqrt_a = alpha_bar[t].sqrt()[:, None, None, None].to(torch.bfloat16)
            sqrt_1ma = (1.0 - alpha_bar[t]).sqrt()[:, None, None, None].to(torch.bfloat16)
            x_noisy = sqrt_a * x0 + sqrt_1ma * noise

            drop = (torch.rand(x0.size(0), 1, 1, device=DEVICE) < 0.1).to(torch.bfloat16)
            ctx_in = ctx * (1.0 - drop)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x_noisy, t, ctx_in)
                loss = F.mse_loss(pred, noise)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lr_sched.step()

            # EMA decay 0.999 for cleaner convergence over 1000 epochs
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p, 0.001)

            total_loss += loss.item()

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:04d}/{epochs} | Loss: {total_loss / len(loader):.4f} | LR: {lr_sched.get_last_lr()[0]:.6f}")

        if epoch % 100 == 0 or epoch == 1:
            torch.save(ema_model.state_dict(), "mini_sd_pokemon_v2_ema.pt")
            save_sample_grid(ema_model, vae, sample_cond, alpha_bar, epoch)
            print(f"  -> Saved samples/epoch_{epoch:04d}.png")

if __name__ == "__main__":
    train()