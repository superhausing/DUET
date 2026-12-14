function [Z, it] = qp_simplex_ipm_oct(H, F, max_iter, tol)
% Batched primal-dual interior-point solver (Mehrotra predictor-corrector) for
%     min_z 0.5 z'Hz + f'z  s.t. z >= 0, 1'z = 1     for every column f of F (m x n); H (m x m) PD.
% Octave port of baselines/py/qp_ipm.py (without the crossover): the per-column Newton systems (H + diag(s./z))
% are factorised by a Cholesky that loops over the m rows and is vectorised over the n columns.
% Insensitive to the conditioning of H (unlike FISTA); inactive bounds end at ~1e-12 (strictly positive).
if nargin < 3 || isempty(max_iter), max_iter = 60; end
if nargin < 4 || isempty(tol), tol = 1e-13; end
[m, n] = size(F);
H = (H + H') / 2;
sc = max(max(abs(H(:))), max(abs(F(:))));
H = H / sc; F = F / sc;
z = ones(m, n) / m;
g0 = H * z + F;
y = min(g0, [], 1) - 1;
s = g0 - y;
fn = 1 + max(abs(F), [], 1);
Hd = repmat(H, [1, 1, n]);
for it = 1:max_iter
  rd = H * z + F - y - s;
  rp = sum(z, 1) - 1;
  mu = sum(z .* s, 1) / m;
  if all(max(abs(rd), [], 1) <= tol * fn & abs(rp) <= tol & mu <= tol * fn)
    break;
  end
  d = s ./ z;
  W = Hd;
  for i = 1:m
    W(i, i, :) = W(i, i, :) + reshape(d(i, :), 1, 1, n);
  end
  L = chol_batched(W);
  b = chol_solve_batched(L, ones(m, n));
  eb = sum(b, 1);
  % predictor
  [dz_a, dy_a, ds_a] = newton_dir(L, b, eb, rd, rp, z, s, -z .* s);
  ap = step_len(z, dz_a); ad = step_len(s, ds_a);
  mu_aff = sum((z + ap .* dz_a) .* (s + ad .* ds_a), 1) / m;
  sigma = min(max(mu_aff ./ max(mu, 1e-300), 0), 1) .^ 3;
  % corrector
  [dz, dy, ds] = newton_dir(L, b, eb, rd, rp, z, s, -z .* s - dz_a .* ds_a + sigma .* mu);
  ap = step_len(z, dz); ad = step_len(s, ds);
  z = z + ap .* dz; y = y + ad .* dy; s = s + ad .* ds;
end
Z = z;
end

function [dz, dy, ds] = newton_dir(L, b, eb, rd, rp, z, s, rc)
g = -rd + rc ./ z;
a = chol_solve_batched(L, g);
dy = (-rp - sum(a, 1)) ./ eb;
dz = a + b .* dy;
ds = (rc - s .* dz) ./ z;
end

function a = step_len(x, dx)
r = -x ./ dx;
r(dx >= 0) = Inf;
a = min(0.995 * min(r, [], 1), 1);
end

function L = chol_batched(W)
% lower Cholesky factors of every page W(:,:,j) (m x m x n), loops over rows, vectorised over pages
[m, ~, n] = size(W);
L = zeros(m, m, n);
for k = 1:m
  if k > 1
    dkk = W(k, k, :) - sum(L(k, 1:k-1, :) .^ 2, 2);
  else
    dkk = W(k, k, :);
  end
  dkk = sqrt(max(dkk, 1e-300));
  L(k, k, :) = dkk;
  if k < m
    if k > 1
      L(k+1:m, k, :) = (W(k+1:m, k, :) - sum(L(k+1:m, 1:k-1, :) .* L(k, 1:k-1, :), 2)) ./ dkk;
    else
      L(k+1:m, k, :) = W(k+1:m, k, :) ./ dkk;
    end
  end
end
end

function x = chol_solve_batched(L, B)
% solve L L' x_j = b_j for every column j (B: m x n)
[m, n] = size(B);
Lr = permute(L, [1, 3, 2]);  % m x n x m : Lr(i,j,k) = L(i,k,j)
yv = zeros(m, n);
for i = 1:m
  acc = B(i, :);
  if i > 1
    acc = acc - sum(reshape(Lr(i, :, 1:i-1), n, i-1)' .* yv(1:i-1, :), 1);
  end
  yv(i, :) = acc ./ reshape(Lr(i, :, i), 1, n);
end
x = zeros(m, n);
for i = m:-1:1
  acc = yv(i, :);
  if i < m
    acc = acc - sum(reshape(Lr(i+1:m, :, i), m-i, n) .* x(i+1:m, :), 1);
  end
  x(i, :) = acc ./ reshape(Lr(i, :, i), 1, n);
end
end
