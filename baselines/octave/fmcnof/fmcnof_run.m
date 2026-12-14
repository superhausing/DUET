function fmcnof_run(dataname, seed, outfile, madds, A_ext_file)
% One (dataset, seed): FMCNOF copy for m = k + madds(i).
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/benyangxjtu_FMCNOF']);                % official helpers (read-only)
addpath([ws '/baselines/octave/shims']);                     % mapstd
addpath([ws '/baselines/octave/fmcnof']);
load([[ws '/data/conv/'] dataname '.mat']);
k = numel(unique(Y)); n = numel(Y);
C = numel(madds);
L = zeros(C, n, 'int16'); T = zeros(1, C); cfg = zeros(C, 1);
for r = 1:C
  opts = struct();
  if nargin >= 5 && ~isempty(A_ext_file), E = load(A_ext_file); opts.A_ext = E.A; end
  t0 = tic;
  out = fmcnof_x(X, Y(:), k + madds(r), seed, opts);
  T(r) = toc(t0);
  L(r, :) = int16(out.labels(:)'); cfg(r) = madds(r);
  printf('%s seed=%d m=k+%d: %.1fs ncl=%d\n', dataname, seed, madds(r), T(r), numel(unique(out.labels)));
  fflush(stdout);
end
save('-v7', outfile, 'L', 'T', 'cfg', 'seed');
end
