function [Z, it] = qp_simplex_oct(H, F, Z0, max_iter, tol)
% Vectorised solver for  min_z 0.5 z'Hz + f'z  s.t. z >= 0, 1'z = 1  for every column f of F (m x n).
% Octave port of the user's core.qp_simplex (FISTA with per-column adaptive restart, step 1/lambda_max(H),
% stop when max |Z_t - Z_{t-1}| < tol, checked every 10 iterations). Replaces the per-sample quadprog loops
% of the official codes (same convex QP; verified against quadprog, see results/baselines/README.md).
if nargin < 3 || isempty(Z0), Z0 = ones(size(F)) / size(F, 1); end
if nargin < 4 || isempty(max_iter), max_iter = 20000; end
if nargin < 5 || isempty(tol), tol = 1e-10; end
H = (H + H') / 2;
L = max(eig(H));
step = 1 / max(L, 1e-12);
Z = Z0; Y = Z;
t = ones(1, size(F, 2));
it = 0;
for it = 1:max_iter
  G = H * Y + F;
  Zn = proj_simplex_cols(Y - step * G);
  restart = sum((Y - Zn) .* (Zn - Z), 1) > 0;
  tn = (1 + sqrt(1 + 4 * t .* t)) / 2;
  tn(restart) = 1;
  beta = (t - 1) ./ tn;
  beta(restart) = 0;
  Y = Zn + beta .* (Zn - Z);
  if mod(it, 10) == 0 && max(abs(Zn(:) - Z(:))) < tol
    Z = Zn;
    return;
  end
  Z = Zn; t = tn;
end
end
