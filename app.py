import spaces  # MUST be the very first import on ZeroGPU!
import os
import random
import requests
import torch
import gradio as gr
from PIL import Image
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel
from train_unet_v2 import MiniUNetV2

DTYPE = torch.bfloat16
VAE_SCALE = 0.18215
CHECKPOINT_PATH = "mini_sd_pokemon_v2_ema.pt"

# Paste your direct GitHub Release asset URL here
RELEASE_URL = "https://github.com/patelpranay600-spec/POKEMON-STABLE-DIFF/releases/download/v-2.0/mini_sd_pokemon_v2_ema.pt"

BEST_PROMPTS = [
    "a drawing of a green pokemon with red eyes",
    "a green and yellow toy with a red nose",
    "a red and white ball with an angry look on its face",
    "a cartoon ball with a smile on it's face",
    "a bunch of balls with faces drawn on them",
    "a cartoon character with a potted plant on his head",
    "a drawing of a pokemon stuffed animal",
    "a picture of a cartoon character with a sword",
    "a drawing of a cartoon character doing a kick",
    "a drawing of a girl with a boxing glove",
    "a picture of a pink and yellow pokemon figure",
    "a purple ball with a skull and cross bones on it",
    "a cartoon picture of a green vegetable with eyes",
    "an image of a cartoon character flying through the air",
    "a drawing of a gray and black dragon",
    "a drawing of a gray and yellow pokemon",
    "a pink bird sitting on top of a white surface",
    "a blue and black object with two eyes",
    "a couple of pokemon standing next to each other",
    "a cartoon picture of a bear holding a baseball bat",
    "a drawing of a blue dragon with red eyes",
    "a drawing of a blue and yellow dragon",
    "a drawing of a fish with a horn on it's head",
    "a fish with a horn on it's head",
    "a cartoon butterfly with a sad look on its face",
    "a drawing of a star with a red eye",
    "a drawing of a star with a jewel in the center",
    "a cartoon character with a big smile on his face",
    "a green and white cartoon character with a sword",
    "a drawing of a woman in a red cape",
    "a yellow and black cartoon character with a big smile",
    "a very cute looking pokemon character",
    "a drawing of a cartoon character with wings",
    "a drawing of a bison with horns and horns",
    "a red fish with a gold crown on its head",
    "a drawing of a very cute looking caterpillar",
    "a blue and yellow dragon flying through the air",
    "a blue and white dragon with its mouth open",
    "a drawing of a blue sea turtle holding a rock",
    "a cartoon character with a smile on his face",
    "a very cute looking pokemon with big eyes",
    "a drawing of a yellow and white pikachu",
    "an origami dog with a pink and blue body",
    "an image of an animal with big eyes",
    "an image of a cartoon character with a big smile",
    "a drawing of a yellow creature with a black nose",
    "a picture of a mushroom with pink eyes",
    "a drawing of a cartoon character holding a knife",
    "a drawing of a dragon with its mouth open",
    "a blue and white stuffed animal sitting on top of a white surface",
    "a blue and white bird with its wings spread",
    "a yellow and black pokemon pokemon character",
    "a yellow bird flying through the air",
    "a blue and white bird with a long tail",
    "a blue and white snake with horns on its head",
    "a drawing of a dragon sitting on its hind legs",
    "a yellow and black insect with large wings",
    "a yellow and black bee with a white background",
    "a cartoon character with a pink and white outfit",
    "a drawing of a cat with a pink tail",
    "a cartoon character with a cat like body",
    "a drawing of a pink cat flying through the air",
    "a drawing of a pikachu with a green leaf on its head",
    "a drawing of a yellow and green pokemon",
    "a drawing of a dinosaur in a dress",
    "a cartoon bird with a hat on its head",
    "a very cute looking pokemon sitting on top of a rock",
    "a cartoon character with a fire on his back",
    "a drawing of a cartoon dinosaur with its mouth open",
    "a drawing of a blue and yellow pokemon",
    "a drawing of a bird with its mouth open",
    "a brown and black animal with a white background",
    "a very cute looking animal with big eyes",
    "a cartoon character with big eyes and a big nose",
    "a drawing of an owl with a crown on its head",
    "a very cute looking cartoon character with big eyes",
    "a red and yellow insect flying through the air",
    "a green and yellow spider with its tongue out",
    "a drawing of a red and yellow insect",
    "a purple and blue dragon flying through the air",
    "a cartoon bird with a bandanna on its head",
    "a drawing of a blue fish with yellow eyes",
    "a cartoon blue fish with a yellow fin",
    "a cartoon pikachu with big eyes and big ears",
    "a pink cat with brown ears sitting down",
    "a pink cartoon character with big eyes",
    "a drawing of a pokemon pikachu in a bowl",
    "a white pokemon with a red and blue tail",
    "a green bird with a red tail and a black nose",
    "a cartoon bird with a scarf around its neck",
    "a drawing of a sheep with a bell on its head",
    "a colorful bird flying through the air",
    "a bird with a long beak flying through the air",
    "a cartoon sheep is kicking a soccer ball",
    "a yellow and white pokemon pokemon character",
]


def ensure_checkpoint():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Downloading {CHECKPOINT_PATH} from GitHub Release...")
        with requests.get(RELEASE_URL, stream=True, allow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(CHECKPOINT_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        print("Download complete.")


# --- Load Models on CPU at Startup (ZeroGPU Requirement) ---
ensure_checkpoint()
print("Loading Mini-SD Pokémon V2 on CPU...")

unet = MiniUNetV2().to("cpu", dtype=DTYPE).eval()
unet.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))

vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=DTYPE).eval()
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=DTYPE).eval()

betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000) ** 2
alpha_bar = torch.cumprod(1.0 - betas, dim=0)


@spaces.GPU(duration=30)
@torch.no_grad()
def generate_pokemon(prompt, num_images, cfg_scale, ddim_steps, seed, randomize_seed):
    device = "cuda"
    unet.to(device)
    vae.to(device)
    text_encoder.to(device)
    ab = alpha_bar.to(device)

    if not prompt or not prompt.strip():
        prompt = random.choice(BEST_PROMPTS)

    if randomize_seed:
        seed = random.randint(0, 2**31 - 1)
    else:
        seed = int(seed)

    num_images = int(num_images)
    ddim_steps = int(ddim_steps)

    # Encode prompt
    tokens = tokenizer(
        [prompt] * num_images,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    cond = text_encoder(**tokens).last_hidden_state
    uncond = torch.zeros_like(cond)

    times = torch.linspace(999, 0, ddim_steps, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(num_images, 4, 32, 32, device=device, dtype=DTYPE, generator=gen)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(ddim_steps):
            t = times[i].repeat(num_images)
            t_prev = times[i + 1] if i + 1 < ddim_steps else torch.tensor(-1, device=device)

            eps_cond = unet(x, t, cond)
            eps_uncond = unet(x, t, uncond)
            eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            a_t = ab[t[0]].to(DTYPE)
            a_prev = (
                ab[t_prev].to(DTYPE)
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=DTYPE)
            )

            x0_pred = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            x = a_prev.sqrt() * x0_pred + (1 - a_prev).sqrt() * eps

        imgs = vae.decode(x / VAE_SCALE).sample

    imgs = ((imgs.float().clamp(-1, 1) + 1) / 2 * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    pil_images = [Image.fromarray(img) for img in imgs]
    return pil_images, f"Seed: {seed} | Prompt: {prompt}"


# --- Gradio Dashboard ---
with gr.Blocks(title="Mini-SD Pokémon Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Mini-SD Pokémon Generator (Trained From Scratch)
        A custom Latent Diffusion U-Net (`SpatialTransformer` + DDIM + CFG) trained from scratch on an RTX 5060 8GB.
        Pick one of the **Best Prompts** below or write your own BLIP-style description!
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            prompt_box = gr.Textbox(
                label="Prompt",
                value=BEST_PROMPTS[0],
                placeholder="e.g., a drawing of a blue dragon with red eyes",
                lines=2,
            )

            with gr.Row():
                preset_dropdown = gr.Dropdown(
                    choices=BEST_PROMPTS,
                    label="Best Prompts Library",
                    value=BEST_PROMPTS[0],
                    scale=3,
                )
                surprise_btn = gr.Button("Surprise Me", scale=1)

            with gr.Row():
                num_images = gr.Slider(1, 4, value=4, step=1, label="Batch Size")
                cfg_scale = gr.Slider(1.0, 12.0, value=5.5, step=0.5, label="CFG Scale")
                ddim_steps = gr.Slider(10, 100, value=50, step=5, label="DDIM Steps")

            with gr.Row():
                seed_input = gr.Number(value=42, label="Seed", precision=0)
                rand_seed = gr.Checkbox(value=True, label="Randomize Seed")

            generate_btn = gr.Button("Generate Pokémon", variant="primary", size="lg")
            info_out = gr.Textbox(label="Generation Info", interactive=False)

        with gr.Column(scale=1):
            gallery = gr.Gallery(
                label="Generated Pokémon",
                columns=2,
                rows=2,
                height="auto",
                object_fit="contain",
            )

    preset_dropdown.change(fn=lambda p: p, inputs=preset_dropdown, outputs=prompt_box)
    surprise_btn.click(
        fn=lambda: random.choice(BEST_PROMPTS),
        inputs=None,
        outputs=prompt_box,
    )
    generate_btn.click(
        fn=generate_pokemon,
        inputs=[prompt_box, num_images, cfg_scale, ddim_steps, seed_input, rand_seed],
        outputs=[gallery, info_out],
    )

if __name__ == "__main__":
<<<<<<< HEAD
    demo.launch()
=======
    demo.launch()
>>>>>>> a63c554 (add images)
