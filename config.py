import argparse
from pathlib import Path


def options(mode):
    parser = argparse.ArgumentParser(description=f"UDMT {mode}")
    parser.add_argument("--image_size", type=int, default=352)
    parser.add_argument("--device", default=None, help="cuda or cpu (automatic by default)")
    parser.add_argument("--output", type=Path, default=Path("runs/UDMT"))
    parser.set_defaults(norm_mean=(0.485, 0.456, 0.406), norm_std=(0.229, 0.224, 0.225))
    if mode != "train":
        parser.add_argument("--checkpoint", type=Path, required=True)
    if mode == "test":
        parser.add_argument("--input", type=Path, required=True)
    else:
        parser.add_argument("--data_root", required=True)
        parser.add_argument("--num_workers", type=int, default=4)
    if mode == "eval":
        parser.add_argument("--test_splits", nargs="+", default=["test_sys", "test_real"])
    if mode == "train":
        parser.add_argument("--train_split", default="train_sys")
        parser.add_argument("--labeled_ratio", type=float, default=0.1)
        parser.add_argument("--split_seed", type=int, default=42)
        parser.add_argument("--batch_size", type=int, default=8)
        parser.add_argument("--max_epochs", type=int, default=60)
        parser.add_argument("--warmup", type=int, default=15)
        parser.add_argument("--rampup", type=int, default=20)
        parser.add_argument("--weights", type=Path, default=Path.home()/".cache/UDMT/backbone.pth")
        parser.add_argument("--from_scratch", action="store_true")
        parser.set_defaults(lr=1e-4, min_lr=1e-6, weight_decay=1e-4, grad_clip=1.0,
                            ema_lambda=0.999, resize_min_scale=0.8, resize_max_scale=1.0,
                            persistent_workers=True, prefetch_factor=2, pin_memory=False)
    cfg = parser.parse_args()
    if mode == "train" and not (0 < cfg.labeled_ratio < 1 and cfg.max_epochs > 0):
        parser.error("Training requires 0 < labeled_ratio < 1 and max_epochs > 0.")
    cfg.output.mkdir(parents=True, exist_ok=True)
    return cfg
