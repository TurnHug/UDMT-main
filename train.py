import torch
from config import options
from data import list_paired_samples, split_labeled_unlabeled, make_loaders
from losses import seg_loss, consistency
from model import UDMT
from utils import save_file_lists, save_json, set_seed, sigmoid_rampup


def copy_student_to_teacher(student, teacher):
    teacher.load_state_dict(student.state_dict())
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)


@torch.no_grad()
def update_teacher_weights(student, teacher, decay):
    for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
        teacher_parameter.mul_(decay).add_(student_parameter, alpha=1.0 - decay)

    for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
        teacher_buffer.copy_(student_buffer)


def _infinite_loader(loader):
    """Yield batches from loader without caching past batches in memory/shm."""
    while True:
        for batch in loader:
            yield batch


def train(cfg):
    set_seed(cfg.split_seed)
    names = list_paired_samples(cfg.data_root, cfg.train_split)
    labeled, unlabeled = split_labeled_unlabeled(names, cfg.labeled_ratio, cfg.split_seed)
    if not unlabeled:
        raise ValueError("UDMT needs both labeled and unlabeled training images.")
    loaders = make_loaders(cfg, labeled, unlabeled)
    save_file_lists(cfg.output / "split.json", labeled, unlabeled, cfg.split_seed, cfg.labeled_ratio)
    save_json(cfg.output / "config.json", {k: str(v) if hasattr(v, "as_posix") else v for k, v in vars(cfg).items()})

    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    student = UDMT(None if cfg.from_scratch else cfg.weights).to(device).train()
    teacher = UDMT().to(device).eval()
    copy_student_to_teacher(student, teacher)
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.max_epochs, cfg.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    cumulative = 0.0
    for epoch in range(1, cfg.max_epochs + 1):
        omega = sigmoid_rampup(epoch - cfg.warmup, cfg.rampup) if epoch > cfg.warmup else 0.0
        labeled_it = _infinite_loader(loaders["labeled"])
        unlabeled_it = _infinite_loader(loaders["unlabeled"])
        steps = len(loaders["labeled"])
        if omega:
            steps = max(steps, len(loaders["unlabeled"]))
        total = 0.0
        for _ in range(steps):
            images, masks, _ = next(labeled_it)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = student(images.to(device))
            sup = seg_loss(out["probs"], masks.to(device))
            weak, strong, _ = next(unlabeled_it)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                with torch.no_grad():
                    target = teacher(weak.to(device))
                pred = student(strong.to(device))
            evidence, mean, weight = consistency(pred, target, omega > 0)
            loss = sup + evidence + omega * mean
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            # HE-EMA starts at the first iteration, including warm-up.
            cumulative = cfg.ema_lambda * cumulative + weight
            update_teacher_weights(student, teacher, 1 - weight / cumulative)
            total += loss.item()
        scheduler.step()
        print(f"Epoch {epoch}/{cfg.max_epochs}  loss={total / steps:.5f}  omega={omega:.4f}")
        torch.save(teacher.state_dict(), cfg.output / "teacher_latest.pth")


if __name__ == "__main__":
    train(options("train"))
