function out = smvsc_x(X, Y, lambda, d, numanchor, seed, opts)
% COPY of the official SMVSC algo_qp.m (Jeaninezpp/SMVSC, ACM MM 2021), also used for FPMVS-CAG (TIP 2022), whose
% released core (wangsiwei2010/FPMVS-CAG/algo_qp.p) is MATLAB P-code that Octave cannot run: FPMVS-CAG's objective
% is SMVSC's with lambda = 0 (its demo calls algo_qp(X,Y,lambda=0,d=k,anchor=k)). Changes [x]:
%  [x] Z-step: the official per-sample quadprog has H = 2(sum alpha^2 + lambda) I (A'A = I, W'W = I), i.e. it is
%      the Euclidean projection of b/(sum alpha^2 + lambda) onto the simplex, b = sum_j A'W_j' x_j; computed exactly
%      and vectorised (proj_simplex_cols). opts.quadprog = 1 restores the official loop (verification only);
%  [x] opts.init: 'first' (official: Z(:,1:m) = eye(m), i.e. the first m samples) | 'rand' (Z(:,randperm(n,m)) =
%      eye(m) after rand('twister',seed)): the only randomness besides the final k-means;
%  [x] labels: litekmeans on the row-normalised UU (all m columns, as the official myNMIACCwithmean), 'MaxIter' 100,
%      'Replicates' 10, rand('twister',seed+1)  (the official evaluation reports the max over 50 k-means runs by
%      ground truth, which is not usable here); outputs U = UU(:,1:k), obj, iter, alpha.
if nargin < 7, opts = struct(); end
use_qp = isfield(opts, 'quadprog') && opts.quadprog;
init = 'first'; if isfield(opts, 'init'), init = opts.init; end
maxIter = 50 ; % the number of iterations
m = numanchor;
numclass = length(unique(Y));
numview = length(X);
numsample = size(Y,1);
W = cell(numview,1);            % di * d
A = zeros(d,m);         % d  * m
Z = zeros(m,numsample); % m  * n
for i = 1:numview
   X{i} = mapstd(X{i}',0,1); % turn into d*n
   di = size(X{i},1);
   W{i} = zeros(di,d);
end
if strcmp(init, 'rand')                                                % [x]
    rand('twister', seed);
    pidx = randperm(numsample, m);
    Z(:, pidx) = eye(m);
else
    Z(:,1:m) = eye(m);
end
alpha = ones(1,numview)/numview;
flag = 1;
iter = 0;
while flag
    iter = iter + 1;
    %% optimize W_i
    AZ = A*Z; % since each view share the same A and Z.
    for iv=1:numview
        C = X{iv}*AZ';
        [U,~,V] = svd(C,'econ');
        W{iv} = U*V';
    end
    %% optimize A
    sumAlpha = 0;
    part1 = 0;
    for ia = 1:numview
        al2 = alpha(ia)^2;
        sumAlpha = sumAlpha + al2;
        part1 = part1 + al2 * W{ia}' * X{ia} * Z';
    end
    [Unew,~,Vnew] = svd(part1,'econ');
    A = Unew*Vnew';
    %% optimize Z
    H = 2*sumAlpha*eye(m)+2*lambda*eye(m);
    H = (H+H')/2;
    if use_qp
        options = optimset( 'Algorithm','interior-point-convex','Display','off');
        for ji=1:numsample
            ff=0;
            for j=1:numview
                C = W{j} * A;
                ff = ff - 2*X{j}(:,ji)'*C;
            end
            Z(:,ji) = quadprog(H,ff',[],[],ones(1,m),1,zeros(m,1),ones(m,1),[],options);
        end
    else                                                               % [x] exact closed form, vectorised
        Bm = 0;
        for j=1:numview
            Bm = Bm + 2 * (W{j} * A)' * X{j};                          % = -ff' for every sample
        end
        Z = proj_simplex_cols(Bm / (2*sumAlpha + 2*lambda));
    end
    %% optimize alpha
    M = zeros(numview,1);
    for iv = 1:numview
        M(iv) = norm( X{iv} - W{iv} * A * Z,'fro')^2;
    end
    Mfra = M.^-1;
    Q = 1/sum(Mfra);
    alpha = Q*Mfra;
    term1 = 0;
    for iv = 1:numview
        term1 = term1 + alpha(iv)^2 * norm(X{iv} - W{iv} * A * Z,'fro')^2;
    end
    term2 = lambda * norm(Z,'fro')^2;
    obj(iter) = term1+ term2;
    if (iter>9) && (abs((obj(iter-1)-obj(iter))/(obj(iter-1)))<1e-3 || iter>maxIter || obj(iter) < 1e-10)
        [UU,~,V]=svd(Z','econ');
        flag = 0;
    end
end
U_normalized = UU ./ repmat(sqrt(sum(UU.^2, 2)), 1,size(UU,2));
rand('twister', seed + 1);                                             % [x]
out.labels = litekmeans(U_normalized, numclass, 'MaxIter', 100, 'Replicates', 10);
out.U = UU(:, 1:min(numclass, size(UU,2)));
out.obj = obj; out.iter = iter; out.alpha = alpha; out.Z = Z;
end
