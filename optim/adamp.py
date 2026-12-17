"""
Source: https://github.com/clovaai/AdamP (v0.3.0)
AdamP
Copyright (c) 2020-present NAVER Corp.
MIT license
"""

import typing as tp
import math
import torch
from torch import jit, Tensor
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer


@jit.script
def projection_channel(p: Tensor, perturb: Tensor, expand_size: tp.List[int], eps: float) -> Tensor:
    p_view = p.view(p.size(0), -1)
    p_n = p / p_view.norm(p=2, dim=1).view(expand_size).add(eps)
    pn_perturb = p_n * perturb
    pnp_view = pn_perturb.view(pn_perturb.size(0), -1)
    perturb -= p_n * pnp_view.sum(dim=1).view(expand_size)
    return perturb


@jit.script
def projection_layer(p: Tensor, perturb: Tensor, expand_size: tp.List[int], eps: float) -> Tensor:
    p_view = p.view(1, -1)
    p_n = p / p_view.norm(p=2, dim=1).view(expand_size).add(eps)
    pn_perturb = p_n * perturb
    pnp_view = pn_perturb.view(1, -1)
    perturb -= p_n * pnp_view.sum(dim=1).view(expand_size)
    return perturb


class AdamP(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, delta=0.1, wd_ratio=0.1, nesterov=False,
                 project_channel=False, foreach=True):
        self.foreach = foreach
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        delta=delta, wd_ratio=wd_ratio, nesterov=nesterov,
                        project_channel=project_channel)
        super(AdamP, self).__init__(params, defaults)

    def _channel_view(self, x):
        return x.view(x.size(0), -1)

    def _layer_view(self, x):
        return x.view(1, -1)

    def _cosine_similarity(self, x, y, eps, view_func):
        x = view_func(x)
        y = view_func(y)

        return F.cosine_similarity(x, y, dim=1, eps=eps).abs_()

    def _projection(self, p, grad, perturb, delta, wd_ratio, eps):
        wd = 1
        expand_size = [-1] + [1] * (len(p.shape) - 1)
        for idx, view_func in enumerate([self._channel_view, self._layer_view]):

            cosine_sim = self._cosine_similarity(grad, p.data, eps, view_func)

            if cosine_sim.max() < delta / math.sqrt(view_func(p.data).size(1)):
                if idx == 0:
                    perturb = projection_channel(p.data, perturb, expand_size, eps)
                else:
                    perturb = projection_layer(p.data, perturb, expand_size, eps)
                return perturb, wd_ratio

        return perturb, wd

    @torch.no_grad()
    def _step_foreach(self, group) -> None:
        '''Same update as the loop in `step`, without its per-parameter GPU->CPU sync
        (`if cosine_sim.max() < ...`) and with far fewer kernel launches.'''
        beta1, beta2 = group['betas']
        eps, lr, delta = group['eps'], group['lr'], group['delta']

        # parameters can have different step counts
        buckets: tp.Dict[int, tp.List[Tensor]] = {}
        for p in group['params']:
            if p.grad is None:
                continue
            state = self.state[p]
            if len(state) == 0:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)
            state['step'] += 1
            buckets.setdefault(state['step'], []).append(p)

        for step, params in buckets.items():
            # matrices first, so that they are a prefix of every list
            # one value per channel (weight_g) first among them: these don't need
            # broadcasting or summation below
            params = sorted(params, key=lambda p: (p.dim() <= 1, p.numel() > p.size(0) if p.dim() > 1 else 0))
            n_proj = sum(p.dim() > 1 for p in params)
            n_flat = sum(p.dim() > 1 and p.numel() == p.size(0) for p in params)
            datas = [p.data for p in params]
            grads = [p.grad.data for p in params]
            exp_avgs = [self.state[p]['exp_avg'] for p in params]
            exp_avg_sqs = [self.state[p]['exp_avg_sq'] for p in params]
            bias_correction1 = 1 - beta1 ** step
            bias_correction2 = 1 - beta2 ** step

            # Adam
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, grads, alpha=1 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1 - beta2)
            denoms = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denoms, math.sqrt(bias_correction2))
            torch._foreach_add_(denoms, eps)
            if group['nesterov']:
                perturbs = torch._foreach_mul(exp_avgs, beta1)
                torch._foreach_add_(perturbs, grads, alpha=1 - beta1)
                torch._foreach_div_(perturbs, denoms)
            else:
                perturbs = torch._foreach_div(exp_avgs, denoms)
            del denoms

            # Projection
            if n_proj > 0:
                P, G, D = datas[:n_proj], grads[:n_proj], perturbs[:n_proj]
                channels = [p.size(0) for p in P]
                device = P[0].device

                def channel_sum(xs: tp.List[Tensor], ys: tp.List[Tensor]) -> Tensor:
                    # sum over everything but dim 0, concatenated over the parameters
                    return torch.cat([
                        x.flatten(1).sum(1) if x.numel() > x.size(0) else x.flatten()
                        for x in torch._foreach_mul(xs, ys)])

                pg, pp, gg, pd = (channel_sum(P, G), channel_sum(P, P),
                                  channel_sum(G, G), channel_sum(P, D))
                # idx[i]: which parameter the i-th channel belongs to
                idx = torch.repeat_interleave(
                    torch.arange(n_proj), torch.tensor(channels)
                ).to(device, non_blocking=True)
                numel = torch.tensor([p.numel() for p in P], dtype=pg.dtype)
                n_ch = torch.tensor(channels, dtype=pg.dtype)
                thr_channel = (delta / (numel / n_ch).sqrt()).to(device, non_blocking=True)
                thr_layer = (delta / numel.sqrt()).to(device, non_blocking=True)

                def layer_sum(x: Tensor) -> Tensor:
                    return x.new_zeros(n_proj).index_add_(0, idx, x)

                def cosine(xy: Tensor, xx: Tensor, yy: Tensor) -> Tensor:
                    return (xy / (xx.sqrt().clamp_min(eps) * yy.sqrt().clamp_min(eps))).abs()

                cos_channel = cosine(pg, pp, gg)
                # max over the channels of each parameter < threshold
                # <=> no channel is >= threshold
                n_above = layer_sum((~(cos_channel < thr_channel[idx])).to(pg.dtype))
                use_channel = n_above == 0
                pp_layer = layer_sum(pp)
                use_layer = ~use_channel & (
                    cosine(layer_sum(pg), pp_layer, layer_sum(gg)) < thr_layer)

                coef_channel = pd / (pp.sqrt() + eps).square()
                coef_layer = layer_sum(pd) / (pp_layer.sqrt() + eps).square()
                coef = torch.where(
                    use_channel[idx], coef_channel,
                    torch.where(use_layer, coef_layer, torch.zeros_like(coef_layer))[idx])
                coefs = [c.view([-1] + [1] * (p.dim() - 1))
                         for c, p in zip(coef.split(channels), P)]
                # _foreach functions fall back to a loop over the parameters when they broadcast
                if n_flat > 0:
                    torch._foreach_addcmul_(D[:n_flat], P[:n_flat], coefs[:n_flat], value=-1.0)
                if n_flat < n_proj:
                    torch._foreach_addcmul_(D[n_flat:], P[n_flat:], coefs[n_flat:], value=-1.0)

            # Weight decay
            wd = lr * group['weight_decay']
            # When wd is below float32 resolution, multiplying by (1 - wd) does nothing.
            if wd > 0 and torch.tensor(1 - wd, dtype=datas[0].dtype).item() != 1.0:
                if n_proj > 0:
                    # double: 1 - wd is not representable in float32 when wd is tiny
                    ratio = torch.where(use_channel | use_layer, group['wd_ratio'], 1.0)
                    decay = (1 - wd * ratio.double()).to(pg.dtype)
                    torch._foreach_mul_(P, list(decay.unbind()))
                if n_proj < len(params):
                    torch._foreach_mul_(datas[n_proj:], 1 - wd)

            # Step
            torch._foreach_add_(datas, perturbs, alpha=-lr / bias_correction1)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            project_channel = group['project_channel']
            if self.foreach and not project_channel:
                self._step_foreach(group)
                continue
            eps = group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                beta1, beta2 = group['betas']
                nesterov = group['nesterov']

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                # Adam
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']

                state['step'] += 1
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])
                step_size = group['lr'] / bias_correction1

                if nesterov:
                    perturb = (beta1 * exp_avg + (1 - beta1) * grad) / denom
                else:
                    perturb = exp_avg / denom

                # Projection
                wd_ratio = 1
                if project_channel:
                    expand_size = [-1] + [1] * (len(p.shape) - 1)
                    perturb = projection_channel(p.data, perturb, expand_size, eps)
                    wd_ratio = group['wd_ratio']
                elif len(p.shape) > 1:
                    perturb, wd_ratio = self._projection(p, grad, perturb, group['delta'],
                                                         group['wd_ratio'], eps)

                # Weight decay
                if group['weight_decay'] > 0:
                    p.data.mul_(1 - group['lr'] * group['weight_decay'] * wd_ratio)

                # Step
                p.data.add_(perturb, alpha=-step_size)

        return loss
