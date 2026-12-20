from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from config import options
from model import load_teacher


@torch.inference_mode()
def predict(cfg):
    net, device = load_teacher(cfg)
    transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(cfg.norm_mean, cfg.norm_std),
    ])
    paths = [cfg.input] if cfg.input.is_file() else sorted(
        p for p in cfg.input.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not paths:
        raise ValueError("No input images found.")
    for path in paths:
        with Image.open(path) as image:
            x = transform(image.convert("RGB")).unsqueeze(0).to(device)
            size = (image.height, image.width)
        result = net(x)
        for key, folder in [("probs", "saliency"), ("uncertainty", "uncertainty")]:
            output = cfg.output / folder
            output.mkdir(exist_ok=True)
            pred = F.interpolate(result[key], size=size, mode="bilinear", align_corners=False)
            pixels = (pred[0, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()
            Image.fromarray(pixels).save(output / (path.stem + ".png"))
    print(f"Saved {len(paths)} pairs of maps to {cfg.output}")


if __name__ == "__main__":
    predict(options("test"))
