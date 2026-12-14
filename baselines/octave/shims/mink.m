function [B, I] = mink(A, k, dim)
% Shim for MATLAB mink (R2017b): k smallest elements along dim (sorted ascending)
if nargin < 3, dim = find(size(A) ~= 1, 1); if isempty(dim), dim = 1; end, end
[B, I] = sort(A, dim, 'ascend');
k = min(k, size(A, dim));
idx = repmat({':'}, 1, ndims(A)); idx{dim} = 1:k;
B = B(idx{:}); I = I(idx{:});
end
