"""Experimental differentiable objectives for Papiti-Math."""
import torch
import torch.nn.functional as F


def context_margin_loss(positive, negative, margin=0.5):
    """Prefer the score of a matching context over a mismatched context."""
    return F.softplus(margin - positive + negative).mean()


def entropy_loss(logits, mask=None):
    """Negative predictive entropy; minimize to discourage overconfidence."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    if mask is not None:
        entropy = entropy[mask.bool()]
    return -entropy.mean() if entropy.numel() else logits.float().sum() * 0


def composite_loss(token_loss, context_loss, diversity_loss, beta=0.3, gamma=0.01):
    """Combine scalar losses; entropy regularization is not a copy metric."""
    return token_loss + beta * context_loss + gamma * diversity_loss
