"""Generates udbgl_x.m (seeded / E7 copy) from the official UDBGL.m by exact, asserted string replacements."""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*3)))
import io
src = io.open((WS + "/ext/huangdonghere_UDBGL/UDBGL.m"), encoding='latin-1').read().replace('\r\n', '\n')
def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)
rep("""function preY = UDBGL(X,c,m,alpha,beta,opts)

if (~exist('opts','var'))
   opts = [];
end
""", """function [preY, info] = udbgl_x(X,c,m,alpha,beta,opts)
% COPY of the official UDBGL.m (huangdonghere/UDBGL, TNNLS 2024). Changes (marked [x]):
%  [x] opts.seed replaces the hard-coded rand('twister',5489) (default 5489 = official);
%  [x] opts.A_ext (1xV cell, m x d_v, in the min-max normalised space) replaces the litekmeans anchors (E7);
%  [x] opts.qp = 'quadprog' (official) | 'fista' (vectorised qp_simplex_oct, same strictly convex QP, exact zeros)
%      | 'fista_dense' (same, then max(Z,1e-10): emulates MATLAB interior-point-convex, whose inactive
%      bounds stay strictly positive -> every anchor is a 'local' neighbour in coclustering_bipartite_fast1);
%  [x] opts.verbose (iteration prints), extra output info (iterations, objective, delta, anchors).

if (~exist('opts','var'))
   opts = [];
end
seed = 5489; if isfield(opts,'seed'), seed = opts.seed; end            % [x]
verbose = 0; if isfield(opts,'verbose'), verbose = opts.verbose; end   % [x]
""")
rep("""QP_options = 'quadprog';
%QP_options = 'SimplexQP_acc';


View = length(X); %The number of views""", """QP_options = 'quadprog';
%QP_options = 'SimplexQP_acc';
ZQP_options = QP_options;                                              % [x] solver for the n-sample Z QPs;
if isfield(opts,'qp'), ZQP_options = opts.qp; end                      % [x] the V-dim delta QP keeps quadprog


View = length(X); %The number of views""")
rep("""    rand('twister',5489);
    tmpIdx = randsample(n,10000,false);""", """    rand('twister',seed);                                              % [x]
    tmpIdx = randsample(n,10000,false);""")
rep("""rand('twister',5489);
[~, AA] = litekmeans(subfea,m,'MaxIter', 20,'Replicates',2,'Distance',Distance); %Calculate the distance based on the input 'Distance'

%Split
temp = 0;
for ia = 1:View
    A{ia} = AA(:, 1 + temp : d(ia) + temp );
    temp = temp + d(ia);
end""", """if isfield(opts,'A_ext')                                                % [x] external anchors (E7)
    A = opts.A_ext;
    m = size(A{1},1);
else
rand('twister',seed);                                                  % [x]
[~, AA] = litekmeans(subfea,m,'MaxIter', 20,'Replicates',2,'Distance',Distance); %Calculate the distance based on the input 'Distance'

%Split
temp = 0;
for ia = 1:View
    A{ia} = AA(:, 1 + temp : d(ia) + temp );
    temp = temp + d(ia);
end
end""")
rep("""    disp([num2str(i),'-th iteration...']);""", """    if verbose, disp([num2str(i),'-th iteration...']); end            % [x]""")
rep("""    Z = updateZ(X,A,alpha,beta,delta,P,Z);""", """    Z = updateZ(X,A,alpha,beta,delta,P,Z,ZQP_options,opts);            % [x] pass Z-QP option (+ opts.tol)""")
rep("""    toc(tic1);
end""", """    if verbose, toc(tic1); end                                         % [x]
end""")
rep("""preY = coclustering_bipartite_fast1(sum_Z, c, IterMaxP);


end""", """preY = coclustering_bipartite_fast1(sum_Z, c, IterMaxP);
info.iters = i; info.obj = res(1:i+1); info.delta = delta; info.A = A; info.ncomp = numel(unique(preY)); % [x]

end""")
rep("""function Z = updateZ(X,A,alpha,beta,delta,P,initZ)
%For quadratic programming (QP) problem, there are two options to obtain
%the solution (i.e. 'SimplexQP_acc' or 'quadprog').
QP_options = 'quadprog';
%QP_options = 'SimplexQP_acc';
""", """function Z = updateZ(X,A,alpha,beta,delta,P,initZ,qpopt,opts_qp)
%For quadratic programming (QP) problem, there are two options to obtain
%the solution (i.e. 'SimplexQP_acc' or 'quadprog').
QP_options = 'quadprog';
%QP_options = 'SimplexQP_acc';
if nargin >= 8, QP_options = qpopt; end                                % [x]
if nargin < 9, opts_qp = struct(); end                                 % [x]
""")
rep("""    Zv = zeros(size(P,2),n);
    parfor ji = 1:n""", """    Zv = zeros(size(P,2),n);
    if strncmpi(QP_options, 'fista', 5)                                % [x] vectorised, same QP for every ji
        FF = -2*A{i}*B + 2 * beta * delta(i) * (full(delZ) - full(P))';
        Z0 = full(initZ{i})'; Z0 = max(Z0, 0); Z0 = Z0 ./ sum(Z0, 1);   % [x] warm start from the previous Z
        qtol = 1e-10; if isfield(opts_qp, 'tol'), qtol = opts_qp.tol; end
        fmax = 50000; if isfield(opts_qp, 'fista_max'), fmax = opts_qp.fista_max; end
        [Zv, itq] = qp_simplex_oct(H, FF, Z0, fmax, qtol);              %     (unique minimiser, H is PD)
        if itq >= fmax                                                 % [x] ill-conditioned (small alpha):
            Zv = qp_simplex_ipm_oct(H, FF, 60, 1e-13);                 %     batched interior point instead
        end
        if strcmpi(QP_options, 'fista_dense')                          % [x] emulate MATLAB interior-point:
            Zv = max(Zv, 1e-10);                                       %     inactive bounds stay strictly > 0
        end
        Z{i} = Zv';
        continue;
    end
    parfor ji = 1:n""")
rep("""    S = zeros(n,m);
    for i=1:n
        idxa0 = idxa{i};""", """    global UDBGL_ROWLOOP                                               % [x] vectorised row projections
    if isempty(UDBGL_ROWLOOP) || ~UDBGL_ROWLOOP                        % [x] (same projection onto the simplex
        Vrow = A - 0.5*lambda*dist;                                    % [x]  restricted to the positive
        Vrow(A <= 0) = -Inf;                                           % [x]  entries of A(i,:), exact)
        S = proj_simplex_cols(Vrow')';                                 % [x]
    else
    S = zeros(n,m);
    for i=1:n
        idxa0 = idxa{i};""")
rep("""            S(i,idxa0) = v0;
        end
    end
""", """            S(i,idxa0) = v0;
        end
    end
    end                                                                % [x]
""")
io.open((WS + "/baselines/octave/udbgl/udbgl_x.m"), 'w').write(src)
print("written udbgl_x.m")
