function smvsc_run(dataname, seed, outfile, mults, lambdas, inits, dmult)
% One (dataset, seed): SMVSC copy over mults (anchors = mult*k) x lambdas x inits (cellstr), d = dmult*k.
pkg load statistics
pkg load optim
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/Jeaninezpp_SMVSC']);              % official litekmeans (read-only)
addpath([ws '/baselines/octave/shims']);                 % mapstd
addpath([ws '/baselines/octave/common']);
addpath([ws '/baselines/octave/smvsc']);
load([[ws '/data/conv/'] dataname '.mat']);
k = numel(unique(Y)); n = numel(Y);
if nargin < 7 || isempty(dmult), dmult = 1; end
C = numel(mults) * numel(lambdas) * numel(inits);
L = zeros(C, n, 'int16'); T = zeros(1, C); IT = T; cfg = cell(C, 3); U = cell(1, C);
r = 0;
for a = 1:numel(mults)
  for b = 1:numel(lambdas)
    for c = 1:numel(inits)
      r = r + 1;
      t0 = tic;
      out = smvsc_x(X, Y(:), lambdas(b), dmult * k, min(mults(a) * k, n), seed, struct('init', inits{c}));
      T(r) = toc(t0);
      L(r, :) = int16(out.labels(:)'); IT(r) = out.iter; U{r} = out.U;
      cfg(r, :) = {mults(a), lambdas(b), inits{c}};
      printf('%s seed=%d m=%dk lambda=%g init=%s: %.1fs iters=%d\n', dataname, seed, mults(a), lambdas(b), inits{c}, T(r), IT(r));
      fflush(stdout);
    end
  end
end
save('-v7', outfile, 'L', 'T', 'IT', 'cfg', 'U', 'seed');
end
