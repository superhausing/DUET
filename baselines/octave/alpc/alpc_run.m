function alpc_run(dataname, seeds, outfile, cfgs)
% One (dataset, seed): official ALPC (AAAI 2025) for every row [m alpha beta] of cfgs (anchors = m*k).
% Data as in demo_*.m: raw features, X{v} transposed to d x n, max = 100 iterations.  ALPC itself is
% deterministic (zero initialisation); the seed only enters the final k-means, so Z is computed once per config
% and k-means is run for every seed in `seeds` (identical to separate runs per seed):
% [x] labels: one litekmeans(rownorm(Z'), k, 'MaxIter', 100, 'Replicates', 20) after rand('twister', seed)
%     (official myNMIACCwithmean reports the MAX over 10 such runs w.r.t. the labels, unusable here).
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/Jeaninezpp_SMVSC']);          % litekmeans (byte-identical to ALPC/functions/litekmeans.m)
addpath([ws '/baselines/octave/alpc']);
load([[ws '/data/conv/'] dataname '.mat']);
Y = Y(:); k = numel(unique(Y)); n = numel(Y);
for i = 1:length(X)
  X{i} = double(X{i})';
end
C = size(cfgs, 1);
S = numel(seeds); seed = seeds;
L = zeros(S, C, n, 'int16'); T = zeros(S, C); IT = zeros(1, C); U = cell(1, C);
for r = 1:C
  t0 = tic;
  try
    [A, Z, obj, iter] = alpc_x(X, 100, k, cfgs(r, 1), cfgs(r, 2), cfgs(r, 3));
  catch err   % [x] numerical breakdown (Inf/NaN in svd) for some (alpha, beta): config recorded as failed (L = 0 -> -1)
    printf('%s m=%g alpha=%g beta=%g: FAILED (%s)\n', dataname, cfgs(r, 1), cfgs(r, 2), cfgs(r, 3), err.message);
    T(:, r) = NaN; IT(r) = -1; fflush(stdout);
    continue;
  end
  if any(~isfinite(Z(:)))
    printf('%s m=%g alpha=%g beta=%g: FAILED (non-finite Z)\n', dataname, cfgs(r, 1), cfgs(r, 2), cfgs(r, 3));
    T(:, r) = NaN; IT(r) = -1; fflush(stdout);
    continue;
  end
  Zt = Z';
  Zn = Zt ./ repmat(sqrt(sum(Zt .^ 2, 2)), 1, size(Zt, 2));
  Zn(~isfinite(Zn)) = 0;
  talg = toc(t0);
  for si = 1:S
    t1 = tic;
    rand('twister', seeds(si));
    lab = litekmeans(Zn, k, 'MaxIter', 100, 'Replicates', 20);
    T(si, r) = talg + toc(t1);
    L(si, r, :) = reshape(int16(lab(:)'), 1, 1, n);
  end
  IT(r) = iter;
  printf('%s m=%g alpha=%g beta=%g: %.1fs iters=%d\n', dataname, cfgs(r, 1), cfgs(r, 2), cfgs(r, 3), talg, iter);
  fflush(stdout);
end
save('-v7', outfile, 'L', 'T', 'IT', 'seed');
end
