function out = fmcnof_x(X, Y, m, seed, opts)
% Function COPY of the official FMCNOF main.m script (benyangxjtu/FMCNOF, TIP 2021): one repetition of the loop
% body (the script repeats it 5 times and reports mean/std). Changes [x]:
%  [x] function form; m (number of anchors) is a parameter (script: m = s+3; comments: s+7, s+9 for other data);
%  [x] seed: rand('twister',seed), randn('state',seed) before the (unseeded) litekmeans and the random orthogonal G;
%  [x] opts.A_ext (1xV cell, m x d_v anchors in the per-SAMPLE mapstd space) replaces the litekmeans centres (E7);
%  [x] console output of SimplexQP_ALM suppressed (evalc); returns labels, alpha, objective J, anchors.
if nargin < 5, opts = struct(); end
rand('twister', seed); randn('state', seed);                           % [x]
viewcell = X;
Y = double(Y);
viewmat = [];
V = size(viewcell, 2);
for i = 1:V
    viewcell{i} = double(viewcell{i});
    viewcell{i} = mapstd(viewcell{i});      % NOTE: rows (samples) are standardised, as in the official script
    viewcell0{i} = viewcell{i};
    viewcell{i} = reshape(viewcell0{i}, size(viewcell{i}));
    viewmat = [viewmat viewcell{i}];
end
s = length(unique(Y));
[n, ~] = size(viewmat);
%% k-Means
if isfield(opts, 'A_ext')                                              % [x]
    cluster_centers = cell2mat(opts.A_ext(:)');
    m = size(cluster_centers, 1);
else
    [label, cluster_centers] = litekmeans(viewmat, m);
end
%% Get B
sigma = 1000;
Bcell = GetB2(viewmat, cluster_centers, sigma, s, viewcell);
for i = 1:V
    Bcell{i} = Bcell{i}';
end
%% initialisation
Z = zeros(n, m);
B0 = [];
alphaV1 = [];
J = [];
alphaV = 1/V*ones(1, V);
for i = 1:V
    Z = Z + alphaV(i).*Bcell{i};
end
G = initializeG(m, s, 1e-1);
F = Z*G;
for i = 1:n
    F(i, :) = F(i, :)./sum(F(i, :));
end
for i = 1:V
    Bmat = (Bcell{i})';
    Btemp = reshape(Bmat, m*n, 1);
    B0 = [B0 Btemp];
end
B = B0'*B0;
%% iterations
for iter = 1:30
    [U, S, W] = svd(F'*Z, 'econ');
    G = (U*W')';
    F = Z*G;
    F(F<0) = 0;
    temp5 = reshape(F*G', m*n, 1);
    b = 2*temp5'*B0;
    evalc('[alphaV, val, p] = SimplexQP_ALM(B, b'', 1e-2, 1.05, 1);'); % [x] silence its prints
    alphaV1 = [alphaV1 alphaV];
    Z = zeros(n, m);
    for i = 1:V
        Z = Z + alphaV(i)*Bcell{i};
    end
    J1 = trace(Z'*Z) - 2*trace(F'*Z*G) + trace(G*F'*F*G');
    J = [J J1];
end
[maxv, ind] = max(F, [], 2);
out.labels = ind; out.alpha = alphaV; out.J = J; out.centers = cluster_centers; out.F = F;
end
