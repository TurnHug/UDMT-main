import torch

from .sod_net import UDMT


def load_teacher(cfg):
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = UDMT()
    state = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("teacher", state), strict=True)
    return net.to(device).eval(), device
