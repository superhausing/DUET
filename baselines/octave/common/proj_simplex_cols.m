function X = proj_simplex_cols(V)
% Euclidean projection of every column of V onto the probability simplex (vectorised; = core.proj_simplex).
[m, n] = size(V);
U = sort(V, 1, 'descend');
css = cumsum(U, 1) - 1;
ind = (1:m)';
cond = (U - css ./ ind) > 0;
rho = max(sum(cond, 1), 1);
theta = css(sub2ind([m, n], rho, 1:n)) ./ rho;
X = max(V - theta, 0);
end
