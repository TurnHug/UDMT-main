import torch
import torch.nn.functional as F

from config import options
from data import make_eval_loader
from metrics import RunningSODMetrics
from model import load_teacher
from utils import save_json


@torch.inference_mode()
def evaluate(cfg):
    model, device = load_teacher(cfg)
    results = {}
    for split in cfg.test_splits:
        meter = RunningSODMetrics()
        for images, masks, _ in make_eval_loader(cfg, split):
            probs = model(images.to(device))["probs"]
            pred = F.interpolate(probs, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            meter.update(pred[0, 0].cpu().numpy(), masks[0, 0].numpy())
        results[split] = meter.compute()
        print(split, results[split])
    save_json(cfg.output / "eval_results.json", results)


if __name__ == "__main__":
    evaluate(options("eval"))
