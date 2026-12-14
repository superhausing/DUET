function fastmice_run(dataname, seed, outfile, Ms, ps, Knns, dists)
% One (dataset, seed): seeded FastMICE copy over the grid Ms x ps x Knns x dists (dists: cellstr).
pkg load statistics
warning('off', 'all');
ws = getenv('DUET_WORKSPACE'); if isempty(ws), ws = pwd; end
addpath([ws '/ext/huangdonghere_FastMICE']);      % official files (read-only)
addpath([ws '/baselines/octave/fastmice']);       % seeded copies (_x)
load([[ws '/data/conv/'] dataname '.mat']);
K = numel(unique(Y)); n = numel(Y);
fea = X;
C = numel(Ms) * numel(ps) * numel(Knns) * numel(dists);
L = zeros(C, n, 'int16'); T = zeros(1, C); cfg = cell(C, 4);
r = 0;
for a = 1:numel(Ms)
  for b = 1:numel(ps)
    for c = 1:numel(Knns)
      for e = 1:numel(dists)
        r = r + 1;
        t0 = tic;
        lab = runFastMICE_x(fea, K, Ms(a), ps(b), Knns(c), dists{e}, seed);
        T(r) = toc(t0);
        L(r, :) = int16(lab(:)');
        cfg(r, :) = {Ms(a), ps(b), Knns(c), dists{e}};
        printf('%s seed=%d M=%d p=%d K=%d %s: %.1fs\n', dataname, seed, Ms(a), ps(b), Knns(c), dists{e}, T(r));
        fflush(stdout);
      end
    end
  end
end
save('-v7', outfile, 'L', 'T', 'cfg', 'seed');
end
