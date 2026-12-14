function fmvacc_run(dataname, seed, outfile, mults, betas, lambdas, A_ext_file, loop_proj)
% One (dataset, seed): FMVACC (seeded copy) over mults x betas x lambdas; saves labels, U(top-k), times.
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/wangsiwei2010_NeurIPS22-FMVACC/ours_aligned']);   % official helpers (read-only)
addpath([ws '/baselines/octave/shims']);                                  % mapstd, RandStream
addpath([ws '/baselines/octave/common']);                            % proj_simplex_cols
addpath([ws '/baselines/octave/fmvacc']);
load([[ws '/data/conv/'] dataname '.mat']);
k = numel(unique(Y)); n = numel(Y);
if nargin < 4 || isempty(mults), mults = [1 2 5]; end
if nargin < 5 || isempty(betas), betas = [0.01 1 100]; end
if nargin < 6 || isempty(lambdas), lambdas = [0, 1e-4, 1, 1e4]; end
opts = struct();
if nargin >= 8 && ~isempty(loop_proj), opts.loop_proj = loop_proj; end
C = numel(mults) * numel(betas) * numel(lambdas);
L = zeros(C, n, 'int16'); T = zeros(1, C); IT = zeros(1, C); cfg = zeros(C, 3); U = cell(1, C);
r = 0;
for im = 1:numel(mults)
  for ib = 1:numel(betas)
    if nargin >= 7 && ~isempty(A_ext_file)
      E = load(A_ext_file); opts.A_ext = E.A;
    end
    t0 = tic;
    out = fmvacc_x(X, Y, mults(im) * k, betas(ib), lambdas, seed, opts);
    tloop = toc(t0) - sum(out.talign);
    for il = 1:numel(lambdas)
      r = r + 1;
      L(r, :) = int16(out.labels(:, il)');
      T(r) = tloop + out.talign(il);
      IT(r) = out.iter; cfg(r, :) = [mults(im), betas(ib), lambdas(il)];
      U{r} = out.UU{il};
    end
    printf('%s seed=%d m=%dk beta=%g: loop %.1fs iters=%d\n', dataname, seed, mults(im), betas(ib), tloop, out.iter);
    fflush(stdout);
  end
end
save('-v7', outfile, 'L', 'T', 'IT', 'cfg', 'U', 'seed');
end
