import torch
from datasets import load_dataset
from torchvision import transforms
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel
from tqdm import tqdm

DEVICE = "cuda"
IMG_SIZE = 256
VAE_SCALE = 0.18215  # Standard SD latent scaling factor

def main():
    ds = load_dataset("reach-vb/pokemon-blip-captions", split="train")
    
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(DEVICE, dtype=torch.bfloat16).eval()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE, dtype=torch.bfloat16).eval()

    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [-1, 1]
    ])

    latents_list, embeds_list = [], []

    with torch.no_grad():
        for item in tqdm(ds, desc="Caching latents"):
            img = item["image"].convert("RGB")
            text = item["text"]

            # Encode text once
            tokens = tokenizer(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(DEVICE)
            text_emb = text_encoder(**tokens).last_hidden_state.cpu().to(torch.float16)  # [1, 77, 512]

            # Cache both original and horizontally flipped image to double dataset size
            for variant in [img, img.transpose(0)]:
                x = tfm(variant).unsqueeze(0).to(DEVICE, dtype=torch.bfloat16)
                latent = vae.encode(x).latent_dist.sample() * VAE_SCALE  # [1, 4, 32, 32]
                latents_list.append(latent.cpu().to(torch.float16))
                embeds_list.append(text_emb)

    torch.save({
        "latents": torch.cat(latents_list, dim=0),
        "embeds": torch.cat(embeds_list, dim=0),
    }, "pokemon_cache.pt")
    print(f"Saved {len(latents_list)} cached pairs to pokemon_cache.pt")

if __name__ == "__main__":
    main()