function fdagf_run(dataname, seed, outfile, alphas, lmds, R)
% One (dataset, seed): FDAGF copy over alphas x lmds (R anchor sets {k,...,Rk}).
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/Jeaninezpp_FDAGF']);                  % official helpers (read-only)
addpath([ws '/baselines/octave/shims']);                     % mapstd
addpath([ws '/baselines/octave/common']);
addpath([ws '/baselines/octave/fdagf']);
load([[ws '/data/conv/'] dataname '.mat']);
k = numel(unique(Y)); n = numel(Y);
if nargin < 6, R = 4; end
C = numel(alphas) * numel(lmds);
L = zeros(C, n, 'int16'); T = zeros(1, C); IT = T; cfg = zeros(C, 2); U = cell(1, C);
r = 0; pre = [];
for a = 1:numel(alphas)
  for b = 1:numel(lmds)
    r = r + 1;
    t0 = tic;
    out = fdagf_x(X, Y(:), alphas(a), lmds(b), R, seed, pre);
    pre = out.pre;
    T(r) = toc(t0);
    L(r, :) = int16(out.labels(:)'); IT(r) = out.iter; cfg(r, :) = [alphas(a), lmds(b)];
    U{r} = out.U(:, 1:min(k, size(out.U, 2)));
    printf('%s seed=%d alpha=%g lmd=%g: %.1fs iters=%d\n', dataname, seed, alphas(a), lmds(b), T(r), IT(r));
    fflush(stdout);
  end
end
save('-v7', outfile, 'L', 'T', 'IT', 'cfg', 'U', 'seed');
end
