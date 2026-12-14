function udbgl_run(dataname, seed, outfile, ms, alphas, betas, qp, A_ext_file)
% Runs the seeded UDBGL copy for one (dataset, seed) over the grid ms x alphas x betas and saves labels.
% ms are multiples of c (number of clusters); A_ext_file (optional): .mat with cell A (1xV, m x d_v) and seed.
pkg load optim
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/huangdonghere_UDBGL']);        % official helper files (read-only)
addpath([ws '/baselines/octave/shims']);         % graphconncomp shim
addpath([ws '/baselines/octave/shims']);
addpath([ws '/baselines/octave/common']);        % qp_simplex_oct
addpath([ws '/baselines/octave/udbgl']);         % udbgl_x (must shadow nothing official)
load([[ws '/data/conv/'] dataname '.mat']);      % X (1xV cell), Y
c = numel(unique(Y)); n = numel(Y);
if nargin < 7 || isempty(qp), qp = 'quadprog'; end
L = zeros(numel(ms) * numel(alphas) * numel(betas), n, 'int16');
T = zeros(1, size(L, 1)); IT = T; NC = T; cfg = zeros(size(L, 1), 3);
r = 0;
for im = 1:numel(ms)
  for ia = 1:numel(alphas)
    for ib = 1:numel(betas)
      r = r + 1;
      opts = struct('seed', seed, 'qp', qp, 'tol', 1e-8, 'fista_max', 500);   % warm-started FISTA (tol 1e-8, <= 500 it.), else IPM
      if nargin >= 8 && ~isempty(A_ext_file)
        E = load(A_ext_file); opts.A_ext = E.A;
      end
      t0 = tic;
      [lab, info] = udbgl_x(X, c, ms(im) * c, alphas(ia), betas(ib), opts);
      T(r) = toc(t0);
      L(r, :) = int16(lab(:)');
      IT(r) = info.iters; NC(r) = info.ncomp; cfg(r, :) = [ms(im), alphas(ia), betas(ib)];
      printf('%s seed=%d m=%dc alpha=%g beta=%g: %.1fs iters=%d ncomp=%d\n', dataname, seed, ms(im), alphas(ia), betas(ib), T(r), IT(r), NC(r));
      fflush(stdout);
    end
  end
end
save('-v7', outfile, 'L', 'T', 'IT', 'NC', 'cfg', 'seed');
end
