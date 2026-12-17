"""Objectives for cross-fitted distillation and prediction-powered training."""

import torch
from torch.nn import functional as F

from src.pnu import bce_risks


def head_outputs(head, cls):
    discriminative = torch.tanh(head.dense(head.dropout(cls)))
    projection_input = head.dropout(discriminative)
    return head.out_proj(projection_input).float(), discriminative.float(), projection_input


def distillation(logits, representation, probability, target):
    q = torch.stack((1 - probability, probability), dim=1)
    kl = F.kl_div(logits.log_softmax(dim=1), q, reduction='batchmean')
    mse = F.mse_loss(representation, target)
    return kl, mse


def logit_gap(logits):
    return logits[:, 1] - logits[:, 0]


def soft_risk(logits, target, weights=None, *, bounded=False):
    if bounded:
        p = logits.sigmoid()
        cost = 2 * (target * (1 - p).square() + (1 - target) * p.square())
    else:
        cost = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    return cost.mean() if weights is None else (cost * weights).sum()


def prior_weights(y, prior):
    return torch.where(y == 1, prior / y.sum(), (1 - prior) / (1 - y).sum())


def projection_gradient(h, residual):
    """One signed row plus bias of the final two-output layer. The other row is its negative."""
    return torch.cat((residual @ h.float(), residual.sum().reshape(1)))


class PowerEMA:
    """Bias-corrected centered EMA of batch gradient dot products."""

    def __init__(self):
        self.state = {}

    def weight(self):
        if self.state.get('count', 0) < 2:
            return 0.5
        return float((-self.state['cov'] / (self.state['var'] + 1e-12)).clamp(0, 1))

    @torch.no_grad()
    def update(self, g, d):
        g, d = g.double(), d.double()
        if not self.state:
            self.state.update(g=g, d=d, mass=.05, count=1, cov=g.new_zeros(()), var=g.new_zeros(()))
            return
        s = self.state
        mass = .95 * s['mass'] + .05
        weight = .05 / mass
        dg, dd = g - s['g'], d - s['d']
        s.update(g=s['g'] + weight * dg, d=s['d'] + weight * dd, mass=mass, count=s['count'] + 1,
                 cov=(1 - weight) * (s['cov'] + weight * (dg @ dd)),
                 var=(1 - weight) * (s['var'] + weight * (dd @ dd)))


def prediction_risk(arm, logits, projection, y, prior, q_l, q_u, pnu_mode, ema):
    z = logit_gap(logits)
    n = len(y)
    labeled, unlabeled = z[:n], z[n:]
    weights = prior_weights(y, prior)
    sup = soft_risk(labeled, y, weights)
    stats = dict(supervised=sup.detach(), max_abs_logit=z.detach().abs().max(),
                 extreme_fraction=(z.detach().abs() >= 10).float().mean())
    if arm == 'B0':
        return sup, stats
    if arm == 'B1':
        risks = bce_risks(labeled[y == 1], labeled[y == 0], unlabeled, prior)
        stats.update({k: value.detach() for k, value in risks.items()})
        stats['lambda'] = .5
        return (risks['pn'] + risks[pnu_mode]) / 2, stats

    bounded = arm in ('B7', 'B8', 'B9')
    corrected = arm not in ('B2', 'B8')
    u_risk = soft_risk(unlabeled, q_u, bounded=bounded)
    corr = soft_risk(labeled, q_l, weights, bounded=bounded) if corrected else labeled.new_zeros(())
    weight = ema.weight() if arm == 'B5' else .5
    with torch.no_grad():
        h_l, h_u = projection[:n], projection[n:]
        p_l, p_u = labeled.sigmoid(), unlabeled.sigmoid()
        g = projection_gradient(h_l, (p_l - y) * weights)
        u_residual = (p_u - q_u) / len(q_u)
        if bounded:
            u_residual = u_residual * (4 * p_u * (1 - p_u))
        d = projection_gradient(h_u, u_residual)
        if corrected:
            l_residual = (p_l - q_l) * weights
            if bounded:
                l_residual = l_residual * (4 * p_l * (1 - p_l))
            d = d - projection_gradient(h_l, l_residual)
        if arm == 'B5':
            ema.update(g, d)
        g_norm, d_norm = g.norm(), d.norm()
        stats.update(u_risk=u_risk.detach(), correction=corr.detach(), lambda_value=weight,
                     g_norm=2**.5 * g_norm, d_norm=2**.5 * d_norm,
                     gradient_cosine=(g @ d) / (g_norm * d_norm).clamp_min(1e-12),
                     effective_aux_ratio=weight * d_norm / g_norm.clamp_min(1e-12),
                     negative_aux=(u_risk.detach() < corr.detach()).float())
    return sup + weight * (u_risk - corr), stats
