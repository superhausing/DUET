"""Batched primal-dual interior-point solver (Mehrotra predictor-corrector) for the simplex QPs
      min_z 0.5 z'Hz + f'z   s.t.  1'z = 1, z >= 0        (every column f of F)
H: (B, m, m) symmetric positive definite, F: (B, m, n).  Solves all B*n problems at once on the GPU.

Why: LMVSC solves these QPs on RAW features with alpha down to 0.01; H = 2 alpha I + 2 A A' is then extremely
ill-conditioned (condition numbers 1e7..1e14), so first-order methods (core.qp_simplex = FISTA) need 1e5+
iterations or stall.  Newton-type interior-point iterations are insensitive to conditioning; MATLAB's
quadprog 'interior-point-convex' (used by the official lmv.m) is of this type, and like it this solver
returns strictly positive (~1e-12) values for inactive bounds.
Every problem is scaled by 1/max(|H|,|f|) (does not change the minimiser).  Stops when all columns satisfy
relative dual residual, primal residual and complementarity <= tol, or after max_iter iterations.
"""
import torch


def _step_len(x, dx, frac=0.995):
    # largest a in (0, 1] with x + a dx >= (1-frac) x, per column; x, dx: (..., m, cols)
    ratio = torch.where(dx < 0, -x / dx, torch.full_like(x, float("inf")))
    a = ratio.amin(-2, keepdim=True)
    return torch.clamp(frac * a, max=1.0)


def qp_simplex_ipm(H, F, max_iter=100, tol=1e-15, col_chunk=None, return_info=False, crossover=True,
                   mem_bytes=6e8):
    B, m, n = F.shape
    dt = torch.float64
    if col_chunk is None:  # keep the (B, cols, m, m) KKT matrices under ~mem_bytes
        col_chunk = int(max(32, min(n, mem_bytes // (B * m * m * 8 * 3))))
    H = H.to(dt); F = F.to(dt)
    H = 0.5 * (H + H.transpose(1, 2))
    scale = torch.maximum(H.abs().amax((1, 2)), F.abs().amax((1, 2))).clamp_min(1e-300).view(B, 1, 1)
    Hs = H / scale
    Z = torch.empty((B, m, n), dtype=dt, device=F.device)
    iters = torch.zeros(B, n, dtype=torch.int64, device=F.device)
    eye = torch.eye(m, dtype=dt, device=F.device)
    e = torch.ones((1, m, 1), dtype=dt, device=F.device)
    for c0 in range(0, n, col_chunk):
        c1 = min(n, c0 + col_chunk)
        f = F[:, :, c0:c1] / scale  # (B, m, c)
        c = c1 - c0
        z = torch.full((B, m, c), 1.0 / m, dtype=dt, device=F.device)
        g0 = torch.bmm(Hs, z) + f
        y = g0.amin(1, keepdim=True) - 1.0  # (B,1,c)
        s = g0 - y  # >= 1, so the start is dual feasible
        fnorm = 1.0 + f.abs().amax(1, keepdim=True)
        done = torch.zeros((B, 1, c), dtype=torch.bool, device=F.device)
        for it in range(max_iter):
            Hz = torch.bmm(Hs, z)
            rd = Hz + f - y - s  # (B,m,c)
            rp = z.sum(1, keepdim=True) - 1.0  # (B,1,c)
            mu = (z * s).sum(1, keepdim=True) / m
            conv = (rd.abs().amax(1, keepdim=True) <= tol * fnorm) & (rp.abs() <= tol) & (mu <= tol * fnorm)
            done = done | conv
            iters[:, c0:c1] += (~done[:, 0, :]).long()
            if bool(done.all()):
                break
            d = s / z  # (B,m,c)
            W = Hs.unsqueeze(1) + torch.diag_embed(d.transpose(1, 2))  # (B,c,m,m)
            Lc, info = torch.linalg.cholesky_ex(W)
            if bool((info != 0).any()):  # numerical safeguard: tiny diagonal shift
                W = W + 1e-12 * eye
                Lc, info = torch.linalg.cholesky_ex(W)

            def solve(rhs):  # rhs (B,m,c) -> (B,m,c)
                return torch.cholesky_solve(rhs.transpose(1, 2).unsqueeze(-1), Lc).squeeze(-1).transpose(1, 2)

            b = solve(e.expand(B, m, c).contiguous())  # W b = 1
            eb = b.sum(1, keepdim=True)

            def newton(rc):
                g = -rd + rc / z
                a = solve(g)
                dy = (-rp - a.sum(1, keepdim=True)) / eb
                dz = a + b * dy
                ds = (rc - s * dz) / z
                return dz, dy, ds

            # predictor (affine scaling)
            dz_a, dy_a, ds_a = newton(-z * s)
            ap = _step_len(z, dz_a); ad = _step_len(s, ds_a)
            mu_aff = ((z + ap * dz_a) * (s + ad * ds_a)).sum(1, keepdim=True) / m
            sigma = (mu_aff / mu.clamp_min(1e-300)).clamp(0, 1) ** 3
            # corrector
            dz, dy, ds = newton(-z * s - dz_a * ds_a + sigma * mu)
            ap = _step_len(z, dz); ad = _step_len(s, ds)
            keep = done.to(dt)  # converged columns are frozen
            z = z + (1 - keep) * ap * dz
            y = y + (1 - keep) * ad * dy
            s = s + (1 - keep) * ad * ds
        if crossover:
            z = _crossover(Hs, f, z, s)
        Z[:, :, c0:c1] = z
    if return_info:
        return Z, dict(iters=iters, max_iter=int(iters.max()))
    return Z, int(iters.max())


def _crossover(Hs, f, z, s, kkt_tol=1e-9):
    """Active-set 'crossover' after the IPM: free set = {i: z_i > s_i}; solve the equality-constrained QP
    on the free set exactly (masked KKT system, batched); accept it for a column if it is primal feasible
    (z >= 0) and dual feasible on the bound set (g_i - y >= -kkt_tol * (1 + |g|)); otherwise keep the IPM point.
    For a correct active set this returns the exact minimiser (exact zeros), like an active-set quadprog."""
    B, m, c = z.shape
    free = (z > s)  # (B,m,c)
    fr = free.transpose(1, 2).to(z.dtype)  # (B,c,m)
    Hm = Hs.unsqueeze(1) * fr.unsqueeze(-1) * fr.unsqueeze(-2)  # zero rows/cols of bound variables
    Hm = Hm + torch.diag_embed(1.0 - fr)  # identity on bound variables
    rhs = torch.stack([-(f.transpose(1, 2) * fr), fr], -1)  # (B,c,m,2)
    sol = torch.linalg.solve(Hm, rhs)  # (B,c,m,2)
    a, b = sol[..., 0], sol[..., 1]  # (B,c,m)
    yv = (1.0 - a.sum(-1, keepdim=True)) / b.sum(-1, keepdim=True).clamp_min(1e-300)
    zc = (a + b * yv) * fr  # (B,c,m)
    g = torch.bmm(Hs, zc.transpose(1, 2)) + f  # (B,m,c)
    dual = (g - yv.transpose(1, 2))  # (B,m,c) = s on the bound set
    gscale = 1.0 + g.abs().amax(1, keepdim=True)
    ok = (zc.transpose(1, 2) >= -1e-14).all(1, keepdim=True) & \
         ((dual >= -kkt_tol * gscale) | free).all(1, keepdim=True) & torch.isfinite(zc).all(-1).unsqueeze(1).transpose(1, 2).reshape(B, 1, c)
    zc = zc.transpose(1, 2).clamp_min(0)
    zc = zc / zc.sum(1, keepdim=True)
    return torch.where(ok, zc, z)


def fw_gap(H, F, Z):
    """Frank-Wolfe gap per column: g'z - min_i g_i >= f(z) - f*  (g = Hz + f). Returns (B, n)."""
    G = torch.bmm(H, Z) + F
    return (G * Z).sum(1) - G.amin(1)
