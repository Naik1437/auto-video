import time, os, torch
from diffusers import AutoPipelineForText2Image
torch.set_num_threads(os.cpu_count())
style = ("hand-drawn cartoon illustration, simple characters with round heads and dot eyes, thick clean ink outlines, "
         "warm muted earthy colors, soft paper texture, storybook explainer style")
prompts = ["a grey fighter jet flying low over jagged snowy Himalayan peaks",
           "a cartoon young man on a sofa watching a fighter jet show on TV, cozy living room",
           "cartoon Indian soldiers raising the tricolour flag on top of a snowy peak, joyful"]
os.makedirs("samples", exist_ok=True)
for model in ["stabilityai/sd-turbo"]:
    t = time.time()
    pipe = AutoPipelineForText2Image.from_pretrained(model, torch_dtype=torch.float32)
    pipe.enable_attention_slicing()
    print(model, "load", round(time.time() - t), "s", flush=True)
    for i, p in enumerate(prompts):
        for steps in (1, 4):
            t = time.time()
            im = pipe(f"{p}, {style}", num_inference_steps=steps, guidance_scale=0.0,
                      width=768, height=432, generator=torch.manual_seed(7)).images[0]
            print(model, i, "steps", steps, round(time.time() - t, 1), "s", flush=True)
            im.save(f"samples/{model.split('/')[1]}_{i}_s{steps}.jpg", quality=90)
