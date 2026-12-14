function out = randsrc(m, n, alphabet)
% Shim for Communications-toolbox randsrc(m,n,alphabet) with equal probabilities
if nargin < 3, alphabet = [-1 1]; end
if nargin < 2, n = m; end
alphabet = alphabet(:)';
out = alphabet(randi(numel(alphabet), m, n));
end
