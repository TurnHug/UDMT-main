import torch
import torch.nn.functional as F


def _soft_iou_loss(probs, targets, eps=1e-6):
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - intersection
    return 1.0 - (intersection + eps) / (union + eps)


def seg_loss(probs, targets):
    probs = probs.float().clamp(1e-6, 1 - 1e-6)
    targets = targets.float()
    return F.binary_cross_entropy(probs, targets) + _soft_iou_loss(probs, targets).mean()


def beta_loglik_from_logits(target_logit, mean_logit, nu):
    """
    Exact log Beta(sigmoid(target_logit) ; p*nu, (1-p)*nu) computed in logit space.

    Uses the exact Gamma recurrence ln Gamma(u) = ln Gamma(u + 1) - ln(u) so that
    lgamma(a) and lgamma(b) never encounter u -> 0+ overflow/0*inf NaN even when
    |mean_logit| > 89 (where sigmoid underflows float32 normals). Also uses
    q = sigmoid(-mean_logit) for accuracy at large positive logits.
    """
    target_logit = target_logit.float()
    mean_logit = mean_logit.float()
    nu = nu.float()
    p = torch.sigmoid(mean_logit)
    q = torch.sigmoid(-mean_logit)
    a = p * nu
    b = q * nu
    return (
        torch.lgamma(nu + 1.0)
        - torch.lgamma(a + 1.0)
        - torch.lgamma(b + 1.0)
        + F.logsigmoid(mean_logit)
        + F.logsigmoid(-mean_logit)
        + torch.log(nu)
        + (a - 1.0) * F.logsigmoid(target_logit)
        + (b - 1.0) * F.logsigmoid(-target_logit)
    )


def consistency(student, teacher, active):
    """Beta NLL trains evidence even during the segmentation warm-up."""
    z = student["logits"].float()
    target = teacher["logits"].float().detach()
    evidence = -beta_loglik_from_logits(target, z.detach(), student["nu"]).mean()
    # Uniform weighting is equivalent to an all-ones pixel mask.
    mean = seg_loss(z.sigmoid(), target >= 0) if active else z.new_zeros(())
    weight = 1.0 / teacher["uncertainty"].detach().mean().item()
    return evidence, mean, weight
