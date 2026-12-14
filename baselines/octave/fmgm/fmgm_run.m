function fmgm_run(dataname, seed, outfile, amults, knn, A_ext_file)
% One (dataset, seed): FMGM (moetayuko/FMGM, TNNLS 2023) following demo.m via fmgm_core.m (Octave-patched copy).
% Changes [x]: seed (rand('twister',seed), randn('state',seed); the demo is unseeded); per-sample z-score as
% funs/load_dataset.m; B = full(Zv)./sqrt(full(sum(Zv))); grid numanchors = amults(i) * 2^round(log2(round(sqrt(n*knn))));
% optional A_ext_file (cell A, 1xV of m x d_v anchors in the per-sample z-scored space) replaces hKM (E7).
pkg load statistics
pkg load optim
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/baselines/octave/shims']);
addpath([ws '/baselines/octave/fmgm']);
addpath([ws '/baselines/octave/fmgm/funs']);
load([[ws '/data/conv/'] dataname '.mat']);
y = Y(:); n = numel(y);
if nargin < 5 || isempty(knn), knn = 5; end
A_ext = [];
if nargin >= 6 && ~isempty(A_ext_file), E = load(A_ext_file); A_ext = E.A; end
C = numel(amults);
L = zeros(C, n, 'int16'); T = zeros(1, C); cfg = zeros(C, 2); IT = zeros(1, C);
for r = 1:C
  t0 = tic;
  [y_pred, info] = fmgm_core(X, y, knn, seed, A_ext, amults(r));
  T(r) = toc(t0);
  L(r, :) = int16(y_pred(:)'); cfg(r, :) = [amults(r), info.numanchors]; IT(r) = info.iters;
  printf('%s seed=%d anchors=%d: %.1fs iters=%d ncl=%d\n', dataname, seed, info.numanchors, T(r), IT(r), numel(unique(y_pred)));
  fflush(stdout);
end
save('-v7', outfile, 'L', 'T', 'cfg', 'IT', 'seed');
end
