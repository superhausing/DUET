function lmvsc_run(dataname, seed, outfile, numanchor_list, alpha_list)
% Seeded COPY of the official runlmv.m (sckangz/LMVSC): anchors by litekmeans on each RAW view with
% rand('twister',seed) reset before every view (official: 5489), MaxIter 100, Replicates 10; then lmv
% for every alpha. Saves anchors H, graphs S, embeddings U and labels for every config.
pkg load optim
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/sckangz_LMVSC']);          % official litekmeans.m, mySVD.m (read-only)
addpath([ws '/baselines/octave/lmvsc']);     % lmv_x.m (copy of lmv.m with seed param)
load([[ws '/data/conv/'] dataname '.mat']);  % X: 1xV cell (n x d_p), Y: n x 1 (1..k)
y = Y(:); nv = numel(X); ns = length(unique(y)); n = numel(y);
if nargin < 4 || isempty(numanchor_list), numanchor_list = [ns 50 100]; end
if nargin < 5 || isempty(alpha_list), alpha_list = [.01 1 100]; end
numanchor_list = min(numanchor_list, n - 1);
res = struct('numanchor', {}, 'alpha', {}, 'labels', {}, 'U', {}, 'S', {}, 'time', {});
Hs = {};
for j = 1:numel(numanchor_list)
  H = cell(1, nv);
  for i = 1:nv
    rand('twister', seed);
    [~, H{i}] = litekmeans(X{i}, numanchor_list(j), 'MaxIter', 100, 'Replicates', 10);
  end
  Hs{j} = H;
  for i = 1:numel(alpha_list)
    t0 = tic;
    [F, ids, S] = lmv_x(X, y, H, alpha_list(i), seed);
    t = toc(t0);
    r.numanchor = numanchor_list(j); r.alpha = alpha_list(i); r.labels = ids(:); r.U = F; r.S = S; r.time = t;
    res(end + 1) = r;
    printf('%s seed=%d m=%d alpha=%g time=%.1fs\n', dataname, seed, numanchor_list(j), alpha_list(i), t);
    fflush(stdout);
  end
end
save('-v7', outfile, 'res', 'Hs', 'numanchor_list', 'alpha_list', 'seed');
end
