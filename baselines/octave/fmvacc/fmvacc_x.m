function [out] = fmvacc_x(X, Y, m, beta, lambdas, seed, opts)
% COPY of the official FMVACC ours_aligned/algo_qp.m (wangsiwei2010/NeurIPS22-FMVACC) with these changes [x]:
%  [x] seed replaces the hard-coded rand('twister',5489) before each view's litekmeans (default 5489);
%  [x] lambda only enters the final alignment aligned(Zi, lambda); the anchor/graph loop is therefore run
%      once and aligned() is evaluated for every lambda in `lambdas` (identical results, less compute);
%  [x] the per-column EProjSimplex_new loops are replaced by the exact vectorised simplex projection
%      proj_simplex_cols (EProjSimplex_new is a Newton solver for the same projection, tol 1e-10);
%      opts.loop_proj = 1 restores the original loops (used for verification);
%  [x] opts.A_ext (1xV cell, m x d_v) replaces the litekmeans anchors (E7). NOTE: officially the anchors are
%      litekmeans centres of the RAW X{i}, but they are used as A'*mapstd(X{i}')  (standardised data);
%  [x] outputs: UU per lambda, labels per lambda (litekmeans on row-normalised UU, 'Replicates',3 as in the
%      official myNMIACCwithmean, rand('twister', seed+1)), objective, iterations.
if nargin < 7, opts = struct(); end
loop_proj = isfield(opts, 'loop_proj') && opts.loop_proj;
maxIter = 50 ; % the number of iterations
numview = length(X);
numsample = size(Y,1);
k = length(unique(Y));
M = cell(numview,1);
A = cell(1, numview); Zi = cell(1, numview); A0 = cell(1, numview);
for i = 1:numview
   if isfield(opts, 'A_ext')
       A{i} = opts.A_ext{i}';                                         % [x] d x m
   elseif size(X{i},1)<m
       A{i} = initialize(X{i},m);
       A{i} = A{i}';
   else
        rand('twister',seed);                                          % [x]
        [~, A{i}] = litekmeans(X{i},m,'MaxIter', 100,'Replicates',10);
        A{i} = A{i}';
   end
   A0{i} = A{i}';                                                      % [x] initial anchors (m x d), for E7 checks
   X{i} = mapstd(X{i}',0,1); % turn into d*n
   M{i} = (A{i}'*X{i});
   if loop_proj
       pp = zeros(m, numsample);
       for ii=1:numsample
           idx = 1:m;
           pp(idx,ii) = EProjSimplex_new(M{i} (idx,ii));
       end
   else
       pp = proj_simplex_cols(M{i});                                   % [x]
   end
   Zi{i} = pp;
   clear pp;
end
flag = 1;
iter = 0;
while flag
    iter = iter + 1;
    %% optimize A_i
    for ia = 1:numview
        if size(A{ia},1)<size(A{ia},2)
            A{ia} = X{ia}*Zi{ia}'*pinv(Zi{ia}*Zi{ia}');
        else
            C = X{ia}*Zi{ia}';
            [U,~,V] = svd(C,'econ');
            A{ia} = U*V';
        end
    end
   %% optimize Z-i
    for a=1:numview
        M{a} = (A{a}'*X{a})/(1+beta);
        if loop_proj
            pp = zeros(m, numsample);
            for ii=1:numsample
                idx = 1:m;
                pp(idx,ii) = EProjSimplex_new(M{a} (idx,ii));
            end
        else
            pp = proj_simplex_cols(M{a});                              % [x]
        end
        Zi{a} = pp;
        clear pp;
    end
    term1 = 0;
    term2 = 0;
    for iv = 1:numview
        term1 = term1 + norm(X{iv} - A{iv} * Zi{iv},'fro')^2;
        term2 = term2 + norm(Zi{iv},'fro')^2;
    end
    obj(iter) = term1+beta*term2;
    if (iter>9) && (abs((obj(iter-1)-obj(iter))/(obj(iter-1)))<1e-6 || iter>maxIter || obj(iter) < 1e-10)
        flag = 0;
    end
end
out.obj = obj; out.iter = iter; out.lambdas = lambdas; out.A0 = A0;
out.UU = cell(1, numel(lambdas)); out.labels = zeros(numsample, numel(lambdas));
out.talign = zeros(1, numel(lambdas));
for il = 1:numel(lambdas)                                              % [x] every lambda from the same Zi
    t0 = tic;
    [Z,T] = aligned(Zi,lambdas(il));
    [UU,~,~]=svd(Z','econ');
    U_normalized = UU ./ repmat(sqrt(sum(UU.^2, 2)), 1,size(UU,2));
    rand('twister', seed + 1);                                         % [x] k-means of the evaluation
    out.labels(:, il) = litekmeans(U_normalized,k,'MaxIter',100, 'Replicates',3);
    out.UU{il} = UU(:, 1:min(k, size(UU,2)));
    out.talign(il) = toc(t0);
end
end
