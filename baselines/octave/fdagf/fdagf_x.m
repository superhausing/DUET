function out = fdagf_x(X, y, alpha, lmd, R, seed, pre)
% COPY of the official FDAGF demo.m + algorithm.m (Jeaninezpp/FDAGF, AAAI 2023). Changes [x]:
%  [x] seed replaces rand('twister',5489) before the anchor litekmeans (per view and anchor number) and before the
%      final litekmeans (seed+1 there, so the two streams differ);
%  [x] the per-column EProjSimplex_new loop of the Z-update is replaced by the exact vectorised simplex projection;
%  [x] optional `pre` (struct with Xnor, H from a previous call with the same seed) skips recomputing the anchors,
%      which do not depend on (alpha, lmd).
nv = length(X); ns = length(unique(y));
if nargin >= 7 && ~isempty(pre)
  Xnor = pre.Xnor; H = pre.H; numanchor = (1:R) * ns;
else
numanchor = (1:R) * ns;
Xnor = cell(nv, 1); H = cell(nv, length(numanchor));
for ni = 1:nv
    nor = mapstd(X{ni}', 0, 1);   % per-feature standardisation (d x n)
    for nj = 1:length(numanchor)
        rand('twister', seed);                                          % [x]
        [~, anc] = litekmeans(nor', numanchor(nj), 'MaxIter', 100, 'Replicates', 10);
        H{ni, nj} = anc';
    end
    Xnor{ni} = nor;
end
end
out.pre = struct('Xnor', {Xnor}, 'H', {H});
% ---- algorithm.m
X = Xnor; A = H;
num = length(y); k = ns; choice = length(numanchor);
beta = 1/choice * ones(nv, choice);
Zi = cell(nv, choice); Sbar = []; xaz = zeros(nv, choice);
flag = 1; iter = 0; obj = []; maxIter = 50;
while flag
    iter = iter + 1;
    for iv = 1:nv
        for ir = 1:choice
            Q = (A{iv, ir}' * X{iv}) / (1 + alpha);
            Zi{iv, ir} = proj_simplex_cols(Q);                         % [x] exact, vectorised
        end
    end
    for iv = 1:nv
        for ir = 1:choice
            XZ = X{iv} * Zi{iv, ir}';
            [AU, ~, AV] = svd(XZ, 'econ');
            A{iv, ir} = AU * AV';
        end
    end
    for iv = 1:nv
        for ir = 1:choice
            xaz(iv, ir) = norm(X{iv} - A{iv, ir}*Zi{iv, ir}, 'fro')^2 + alpha * norm(Zi{iv, ir}, 'fro')^2;
        end
        proj = -0.5/lmd * xaz(iv, :);
        beta(iv, :) = EProjSimplex_new(proj);
    end
    sumobj = 0;
    for iv = 1:nv
        for ir = 1:choice
            term1 = norm(X{iv} - A{iv, ir}*Zi{iv, ir}, 'fro')^2;
            term2 = norm(Zi{iv, ir}, 'fro')^2;
            term3 = beta(iv, ir)^2;
            sumobj = sumobj + beta(iv, ir) * (term1 + alpha * term2) + lmd * term3;
        end
    end
    obj(end + 1) = sumobj;
    if (iter > 9) && (abs((obj(iter - 1) - obj(iter))/(obj(iter - 1))) < 1e-5 || iter > maxIter || obj(iter) < 1e-10)
        flag = 0;
    end
end
for iv = 1:nv
    for ir = 1:choice
        rowsum = sum(Zi{iv, ir}, 2);
        rowsum_sq = rowsum.^(-1/2);
        rowsum_sq(rowsum_sq == inf) = 0;
        sigma_sq = diag(rowsum_sq);
        Zbar = sigma_sq * Zi{iv, ir};
        Sbar = cat(1, Sbar, sqrt(beta(iv, ir)) * Zbar);
    end
end
[U, ~, ~] = mySVD(Sbar', k);
rand('twister', seed + 1);                                             % [x]
out.labels = litekmeans(U, k, 'MaxIter', 100, 'Replicates', 10);
out.U = U; out.obj = obj; out.iter = iter; out.beta = beta;
end
