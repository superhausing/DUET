function [H, A, Z, iter, obj] = emvgclg_x(X, Y, m, lambda_1, lambda, A, Z0)
% COPY of the official EMVGC-LG my_algo.m (Tracesource/EMVGC-LG @ ca25d8f, ACM MM 2023). Changes [x]:
%  [x] e-step: the per-sample double loop is vectorised (same values);
%  [x] Z-step: the per-sample quadprog(G, e_i, [], [], 1', 1, 0, 1) (strictly the same convex QP over the simplex;
%      the box z <= 1 is implied) is solved for all samples at once by the vectorised FISTA solver
%      qp_simplex_oct (warm-started from the previous Z, tol 1e-6 on max |dZ|, at most 1000 iterations);
%  [x] Z0 (optional) only initialises the QP solver.
maxIter = 40 ; % the number of iterations
numview = length(X);
numsample = size(Y,1);
M = cell(numview,1);
for i = 1:numview
    X{i} = mapstd(X{i}',0,1);
end
if nargin < 7 || isempty(Z0), Z = ones(m, numsample) / m; else, Z = Z0; end
flag = 1;
iter = 0;
while flag
    iter = iter + 1;
    %% optimize Z
    for p = 1:numview
        M{p} = sum(A{p} .^ 2, 1);                                   % M{p}(1,j) = A{p}(:,j)'*A{p}(:,j)
    end
    G = zeros(m,m);
    for p=1:numview
        G = G + A{p}'*A{p};
    end
    G = G+lambda * eye(m);
    e = zeros(m,numsample);
    for p = 1:numview                                               % [x] vectorised
        e = e - (A{p}' * X{p} - lambda_1 * 0.5 * M{p}' * ones(1, numsample));
    end
    Z = qp_simplex_oct(G, e, Z, 1000, 1e-6);                        % [x]
    %% optimize A_i
    for p = 1:numview
        A{p} = X{p}*Z'*pinv(Z*Z'+lambda_1*diag(Z*ones(numsample,1)));
    end
    %% objective (vectorised, same value)
    term1 = 0;
    for p = 1:numview
        AZ = A{p} * Z;
        term1 = term1 + sum(lambda_1 * (M{p} * Z)) + sum(AZ(:) .^ 2) - 2 * sum(sum((X{p}' * A{p})' .* Z));
    end
    term1 = term1 + lambda * sum(Z(:) .^ 2);
    obj(iter) = term1;
    if (iter>9) && (abs((obj(iter-1)-obj(iter))/abs(obj(iter-1)))<1e-3 || iter>maxIter || abs(obj(iter)) < 1e-6)
        [H,~,~]=svd(Z','econ');
        flag = 0;
    end
end
end
