function rcagl_run(dataname, seed, outfile, mults, lambdas)
% One (dataset, seed): official RCAGL demo grid loop (for anchor = mult*k, for lambda) with rcagl_x.
% Labels = the official output y1 (connected components of the learned bipartite graph; their number can
% differ from k when the rank constraint is not reached). NC = number of components.
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/baselines/octave/shims']);             % mapstd
addpath([ws '/baselines/octave/shims']);        % graphconncomp (dmperm)
addpath([ws '/baselines/octave/common']);       % proj_simplex_cols
addpath([ws '/baselines/octave/rcagl']);
load([[ws '/data/conv/'] dataname '.mat']);
Y = Y(:); k = numel(unique(Y)); n = numel(Y);
for i = 1:length(X)
  X{i} = double(X{i});
end
C = numel(mults) * numel(lambdas);
L = zeros(C, n, 'int16'); T = zeros(1, C); IT = zeros(1, C); NC = zeros(1, C);
r = 0;
for a = 1:numel(mults)
  for b = 1:numel(lambdas)
    r = r + 1;
    t0 = tic;
    [~, ~, ~, iter, obj, y1] = rcagl_x(X, Y, min(mults(a) * k, n), lambdas(b), seed);
    T(r) = toc(t0);
    [~, ~, lab] = unique(y1(:));
    L(r, :) = int16(lab(:)'); IT(r) = iter; NC(r) = max(lab);
    printf('%s seed=%d m=%dk lambda=%g: %.1fs iters=%d ncomp=%d\n', dataname, seed, mults(a), lambdas(b), T(r), iter, NC(r));
    fflush(stdout);
  end
end
save('-v7', outfile, 'L', 'T', 'IT', 'NC', 'seed');
end
