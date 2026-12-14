function [S,U,V,y1] = rcagl_cocluster(A, G, c, NITER, islocal)
% Vectorised COPY of RCAGL's coclustering_bipartite_fast_re.m: the per-row / per-column EProjSimplex_new on the
% support {A > 0} is computed for all rows (columns) at once by proj_simplex_masked (same projections; rows with
% empty support stay 0 as in the official loop). graphconncomp: dmperm shim (baselines/octave_shims).
if nargin < 5
    islocal = 1;
end
if nargin < 4
    NITER = 30;
end
lambda = 0.1;
[n,m] = size(G);
G = sparse(G);
a1 = sum(G,2);
D1a = spdiags(1./sqrt(a1),0,n,n);
a2 = sum(G,1);
D2a = spdiags(1./sqrt(a2'),0,m,m);
A1 = D1a*G*D2a;
SS2 = A1'*A1;
SS2 = full(SS2);
[V, ev0, ~]=rcagl_eig1(SS2,m);
V = V(:,1:c);
U=(A1*V)./(ones(n,1)*sqrt(ev0(1:c)'));
U = sqrt(2)/2*U; V = sqrt(2)/2*V;
A = full(A);
if islocal == 1
    mask = A > 0;
else
    mask = true(n, m);
end
D1 = D1a; D2 = D2a;
for iter = 1:NITER
    U1 = D1*U;
    V1 = D2*V;
    dist = L2_dist(U1',V1');
    ad = A-0.5*lambda*dist;
    S = proj_simplex_masked(ad', mask')';      % rows
    Sm = proj_simplex_masked(ad, mask)';       % columns (Sm is m x n)
    S = sparse(S);
    Sm = sparse(Sm);
    SS = (S+Sm')/2;
    d1 = sum(SS,2);
    D1 = spdiags(1./sqrt(d1),0,n,n);
    d2 = sum(SS,1);
    D2 = spdiags(1./sqrt(d2'),0,m,m);
    SS1 = D1*SS*D2;
    SS2 = SS1'*SS1;
    SS2 = full(SS2);
    [V, ev0, ev]=rcagl_eig1(SS2,c);
    U=(SS1*V)./(ones(n,1)*sqrt(ev0'));
    U = sqrt(2)/2*U; V = sqrt(2)/2*V;
    U_old = U;
    V_old = V;
    if length(ev) > c
        fn1 = sum(ev(1:c));
        fn2 = sum(ev(1:c+1));
        if fn1 < c-0.0000001
            lambda = 2*lambda;
        elseif fn2 > c+1-0.0000001
            lambda = lambda/2; U = U_old;V = V_old;
        else
            break;
        end
    else
        fn1 = sum(ev(1:c));
        if fn1 < c-0.0000001
            lambda = 2*lambda;
        else
            break;
        end
    end
end
S = full(S);
SS0=sparse(n+m,n+m); SS0(1:n,n+1:end)=S; SS0(n+1:end,1:n)=S';
[~, y]=graphconncomp(SS0);
y1=y(1:n)';
end

function X = proj_simplex_masked(Vm, mask)
% column-wise Euclidean projection onto the simplex restricted to mask(:,j); zero outside; empty mask -> 0.
Vm(~mask) = -Inf;
[mm, nn] = size(Vm);
Us = sort(Vm, 1, 'descend');
css = cumsum(Us, 1) - 1;
ind = (1:mm)';
cond = (Us - css ./ ind) > 0;
rho = max(sum(cond, 1), 1);
theta = css(sub2ind([mm, nn], rho, 1:nn)) ./ rho;
X = max(Vm - theta, 0);
X(~mask) = 0;
X(:, ~any(mask, 1)) = 0;
end

function d = L2_dist(a,b)
if (size(a,1) == 1)
  a = [a; zeros(1,size(a,2))];
  b = [b; zeros(1,size(b,2))];
end
aa=sum(a.*a); bb=sum(b.*b); ab=a'*b;
d = repmat(aa',[1 size(bb,2)]) + repmat(bb,[size(aa,2) 1]) - 2*ab;
d = real(d);
d = max(d,0);
end

function [eigvec, eigval, eigval_full] = rcagl_eig1(A, c)
if c > size(A,1)
    c = size(A,1);
end
A = max(A,A');
[v, d] = eig(A);
d = diag(d);
[~, idx] = sort(d,'descend');
idx1 = idx(1:c);
eigval = d(idx1);
eigvec = v(:,idx1);
eigval_full = d(idx);
end
