function emvgclg_run(dataname, seed, outfile, mults, lambdas, mus)
% One (dataset, seed): official EMVGC-LG run.m grid loop (anchors m = mult*k by litekmeans per view, then
% for lambda, for mu: my_algo), INCLUDING the official chaining: run.m overwrites A with my_algo's output, so
% every (lambda, mu) after the first of an m starts from the previous config's learned anchors.
% [x] rand('twister', seed) instead of the fixed 5489 before each view's litekmeans (5489 for protocol O);
% [x] labels: one litekmeans(rownorm(H), k, 'MaxIter', 100, 'Replicates', 5) after rand('twister', seed+1)
%     (official myNMIACCwithmean averages 50 such runs' metrics against the labels, unusable here).
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/Jeaninezpp_SMVSC']);          % litekmeans (byte-identical to EMVGC-LG/measure/litekmeans.m)
addpath([ws '/baselines/octave/shims']);             % mapstd
addpath([ws '/baselines/octave/common']);       % qp_simplex_oct, proj_simplex_cols
addpath([ws '/baselines/octave/emvgclg']);
load([[ws '/data/conv/'] dataname '.mat']);
Y = Y(:); k = numel(unique(Y)); n = numel(Y); numview = length(X);
if nargin < 4 || isempty(mults), mults = [1 2 5]; end
if nargin < 5 || isempty(lambdas), lambdas = [0.0001 0.01 0.1 1 100]; end
if nargin < 6 || isempty(mus), mus = [0, 1e-4, 1, 1e4]; end
C = numel(mults) * numel(lambdas) * numel(mus);
L = zeros(C, n, 'int16'); T = zeros(1, C); IT = zeros(1, C); cfg = zeros(C, 3); U = cell(1, C);
r = 0;
for im = 1:numel(mults)
  m = min(mults(im) * k, n);
  t0 = tic;
  A = cell(1, numview);
  for i = 1:numview
    rand('twister', seed);
    [~, A{i}] = litekmeans(X{i}, m, 'MaxIter', 100, 'Replicates', 10);
    A{i} = A{i}';
  end
  time1 = toc(t0);
  for id = 1:numel(lambdas)
    for ic = 1:numel(mus)
      r = r + 1;
      t1 = tic;
      [H, A, Z, iter, obj] = emvgclg_x(X, Y, m, lambdas(id), mus(ic), A);
      Hn = H ./ repmat(sqrt(sum(H .^ 2, 2)), 1, size(H, 2));
      rand('twister', seed + 1);
      lab = litekmeans(Hn, k, 'MaxIter', 100, 'Replicates', 5);
      T(r) = toc(t1) + time1 * (id == 1 && ic == 1);
      L(r, :) = int16(lab(:)'); IT(r) = iter; cfg(r, :) = [mults(im), lambdas(id), mus(ic)];
      U{r} = H(:, 1:min(k, size(H, 2)));
      printf('%s seed=%d m=%dk lambda=%g mu=%g: %.1fs iters=%d\n', dataname, seed, mults(im), lambdas(id), mus(ic), T(r), iter);
      fflush(stdout);
    end
  end
end
save('-v7', outfile, 'L', 'T', 'IT', 'cfg', 'U', 'seed');
end
