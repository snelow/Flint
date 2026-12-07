"""Flow-Matching Schedulers & Solvers (Euler + Extended Reverse-Time SDE / Beta) for Qwen-Image-2.1."""

import math
from typing import Callable, Optional

import torch


def flux_time_shift(mu: float, sigma: float, t: torch.Tensor | float) -> torch.Tensor | float:
    em = math.exp(mu)
    if isinstance(t, torch.Tensor):
        return em / (em + (1.0 / t - 1.0) ** sigma)
    return em / (em + (1.0 / t - 1.0) ** sigma)


def _reg_inc_beta_6_6(x: float) -> float:
    """Regularized incomplete beta I_x(a=0.6, b=0.6) via accurate Gauss-Legendre quadrature (zero scipy dep)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Beta(0.6, 0.6) = Gamma(0.6)^2 / Gamma(1.2)
    B_ab = (math.gamma(0.6) ** 2) / math.gamma(1.2)
    # 16-point Gauss-Legendre on [0, x] with substitution t = u^(1/0.6) -> t^(a-1) dt = (1/0.6) du!
    # Wait: substituting u = t^0.6 removes the t^(-0.4) singularity at t=0 completely!
    # Integral_0^x t^(-0.4) (1 - t)^(-0.4) dt = (1/0.6) * Integral_0^(x^0.6) (1 - u^(5/3))^(-0.4) du
    if x > 0.5:
        return 1.0 - _reg_inc_beta_6_6(1.0 - x)
    u_max = x ** 0.6
    # 12-pt Gauss-Legendre nodes/weights on [-1, 1]
    nodes = [
        -0.9815606342467192, -0.9041172563704749, -0.7699026741943047,
        -0.5873179542866175, -0.3678314989981802, -0.1252334085114689,
         0.1252334085114689,  0.3678314989981802,  0.5873179542866175,
         0.7699026741943047,  0.9041172563704749,  0.9815606342467192,
    ]
    weights = [
        0.0471753363865118, 0.1069393259953184, 0.1600783285433462,
        0.2031674267230659, 0.2334925365383548, 0.2491470458134028,
        0.2491470458134028, 0.2334925365383548, 0.2031674267230659,
        0.1600783285433462, 0.1069393259953184, 0.0471753363865118,
    ]
    half_u = 0.5 * u_max
    acc = 0.0
    for nd, wt in zip(nodes, weights):
        u = half_u * (nd + 1.0)
        t = u ** (1.0 / 0.6)
        acc += wt * ((1.0 - t) ** (-0.4))
    integral = (half_u * acc) / 0.6
    return integral / B_ab


def _beta_ppf_6_6(p: float) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta_6_6(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_sigmas(steps: int, scheduler: str = "simple", shift: float = 0.69) -> torch.Tensor:
    timesteps = 10000
    ts_table = flux_time_shift(shift, 1.0, torch.arange(1, timesteps + 1, dtype=torch.float64) / timesteps)

    if scheduler == "beta":
        sigs = []
        last_t = -1
        for i in range(steps):
            p = 1.0 - (i / steps)
            t_idx = int(round(_beta_ppf_6_6(p) * (timesteps - 1)))
            t_idx = max(0, min(timesteps - 1, t_idx))
            if t_idx != last_t:
                sigs.append(float(ts_table[t_idx]))
                last_t = t_idx
        sigs.append(0.0)
        return torch.tensor(sigs, dtype=torch.float32)

    # Default: ComfyUI `simple` scheduler
    ss = len(ts_table) / steps
    sigs = [float(ts_table[-(1 + int(x * ss))]) for x in range(steps)]
    sigs.append(0.0)
    return torch.tensor(sigs, dtype=torch.float32)


@torch.no_grad()
def sample_flow(
    denoise_fn: Callable[[torch.Tensor, float, int], torch.Tensor],
    noise: torch.Tensor,
    steps: int,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    shift: float = 0.69,
    seed: int = 42,
    s_noise: float = 1.0,
    callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
) -> torch.Tensor:
    """
    Runs flow-matching sampling on `x` starting from pure Gaussian `noise` (sigma_max * noise).
    `denoise_fn(x, sigma_float, step_idx)` returns `denoised = x - sigma * velocity`.
    """
    sigmas = build_sigmas(steps, scheduler=scheduler, shift=shift).to(noise.device)

    if sampler_name == "er_sde":
        # Exact VP ER-SDE-Solver-3 adapted to CONST flow matching (matching ComfyUI k_diffusion sample_er_sde)
        if sigmas[0] >= 1.0:
            sigmas = sigmas.clone()
            sigmas[0] = float(flux_time_shift(shift, 1.0, 1.0 - 1e-4))

        x = noise.float() * sigmas[0]
        half_log_snrs = sigmas[:-1].clamp(1e-6, 1.0 - 1e-6).logit().neg()
        er_lambdas = half_log_snrs.neg().exp()  # sigma_t / (1 - sigma_t)

        def noise_scaler(lam: torch.Tensor) -> torch.Tensor:
            return lam * ((lam ** 0.3).exp() + 10.0)

        point_indice = torch.arange(0, 200.0, dtype=torch.float32, device=x.device)
        gen = torch.Generator(device="cpu").manual_seed(seed + 1337)

        old_denoised = None
        old_denoised_d = None
        n_steps = len(sigmas) - 1

        for i in range(n_steps):
            sigma_i = float(sigmas[i].item())
            denoised = denoise_fn(x.to(torch.float16), sigma_i, i).float()
            if callback is not None:
                callback(i + 1, n_steps, denoised)

            if float(sigmas[i + 1].item()) == 0.0:
                x = denoised
            else:
                stage_used = min(3, i + 1)
                er_lambda_s, er_lambda_t = er_lambdas[i], er_lambdas[i + 1]
                alpha_s = sigmas[i] / er_lambda_s
                alpha_t = sigmas[i + 1] / er_lambda_t
                r_alpha = alpha_t / alpha_s
                r = noise_scaler(er_lambda_t) / noise_scaler(er_lambda_s)

                x = r_alpha * r * x + alpha_t * (1.0 - r) * denoised

                if stage_used >= 2 and old_denoised is not None:
                    dt = er_lambda_t - er_lambda_s
                    lambda_step_size = -dt / 200.0
                    lambda_pos = er_lambda_t + point_indice * lambda_step_size
                    scaled_pos = noise_scaler(lambda_pos)

                    s = torch.sum(1.0 / scaled_pos) * lambda_step_size
                    denoised_d = (denoised - old_denoised) / (er_lambda_s - er_lambdas[i - 1])
                    x = x + alpha_t * (dt + s * noise_scaler(er_lambda_t)) * denoised_d

                    if stage_used >= 3 and old_denoised_d is not None:
                        s_u = torch.sum((lambda_pos - er_lambda_s) / scaled_pos) * lambda_step_size
                        denoised_u = (denoised_d - old_denoised_d) / ((er_lambda_s - er_lambdas[i - 2]) / 2.0)
                        x = x + alpha_t * ((dt ** 2) / 2.0 + s_u * noise_scaler(er_lambda_t)) * denoised_u
                    old_denoised_d = denoised_d

                if s_noise > 0.0:
                    eps = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device)
                    rad = (er_lambda_t ** 2 - (er_lambda_s ** 2) * (r ** 2)).clamp(min=0.0).sqrt()
                    x = x + alpha_t * eps * s_noise * rad

            old_denoised = denoised
        return x.to(torch.float16)

    # Fast Deterministic Flow Euler Solver
    x = noise.float() * sigmas[0]
    n_steps = len(sigmas) - 1
    for i in range(n_steps):
        sigma_cur = float(sigmas[i].item())
        sigma_nxt = float(sigmas[i + 1].item())
        denoised = denoise_fn(x.to(torch.float16), sigma_cur, i).float()
        if callback is not None:
            callback(i + 1, n_steps, denoised)
        if sigma_nxt == 0.0:
            x = denoised
        else:
            d = (x - denoised) / sigma_cur
            x = x + d * (sigma_nxt - sigma_cur)
    return x.to(torch.float16)
