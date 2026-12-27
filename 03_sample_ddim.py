import torch
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel
from torchvision.utils import save_image
from train_unet import MiniUNet  # rename 02_train_unet.py -> train_unet.py to import cleanly
from train_unet_v2 import MiniUNetV2 as MiniUNet
DEVICE = "cuda"
VAE_SCALE = 0.18215

@torch.no_grad()
def sample(prompt, cfg_scale=7.5, ddim_steps=50, out_path="generated_pokemon.png"):
    # Load models
    # Load models (silences the AutoencoderKL warning too)
    unet = MiniUNet().to(DEVICE, dtype=torch.bfloat16).eval()
    unet.load_state_dict(torch.load("mini_sd_pokemon_v2_ema.pt", map_location=DEVICE))

    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse", torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32", torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()

    # Encode conditional prompt + unconditional empty tensor
    tokens = tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(DEVICE)
    cond = text_encoder(**tokens).last_hidden_state
    uncond = torch.zeros_like(cond)

    # Same schedule as training
    betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, device=DEVICE) ** 2
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    # DDIM timestep subsequence
    times = torch.linspace(999, 0, ddim_steps, dtype=torch.long, device=DEVICE)
    x = torch.randn(1, 4, 32, 32, device=DEVICE, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(ddim_steps):
            t = times[i].repeat(1)
            t_prev = times[i + 1] if i + 1 < ddim_steps else torch.tensor(-1, device=DEVICE)

            # Classifier-Free Guidance
            eps_cond = unet(x, t, cond)
            eps_uncond = unet(x, t, uncond)
            eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            a_t = alpha_bar[t].to(torch.bfloat16)
            a_prev = alpha_bar[t_prev].to(torch.bfloat16) if t_prev >= 0 else torch.tensor(1.0, device=DEVICE, dtype=torch.bfloat16)

            # DDIM deterministic step (eta = 0)
            x0_pred = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            x = a_prev.sqrt() * x0_pred + (1 - a_prev).sqrt() * eps

    # Decode latent -> RGB image
    img = vae.decode(x / VAE_SCALE).sample
    img = (img.float().clamp(-1, 1) + 1) / 2
    save_image(img, out_path)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    sample("a purple ball with a skull and cross bones on it")