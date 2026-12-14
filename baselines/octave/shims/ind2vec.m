function V = ind2vec(ind, N)
% Shim for MATLAB NN-toolbox ind2vec: row vector of indices -> sparse N x numel(ind) one-hot
ind = ind(:)';
if nargin < 2, N = max(ind); end
V = sparse(ind, 1:numel(ind), 1, N, numel(ind));
end
