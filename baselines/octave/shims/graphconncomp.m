function [S, C] = graphconncomp(G, varargin)
% Shim for MATLAB Bioinformatics graphconncomp (used by UDBGL on a symmetric bipartite graph):
% connected components of the undirected graph G (for symmetric G, strong = weak components).
% Uses dmperm on spones(G)+spones(G')+speye: for a symmetric pattern with full diagonal the block
% triangular form is block diagonal and its blocks are the connected components.
% Component numbering may differ from MATLAB's (labels are only used as cluster ids).
n = size(G, 1);
A = spones(G) + spones(G') + speye(n);
[p, q, r] = dmperm(A);
S = numel(r) - 1;
C = zeros(1, n);
for i = 1:S
  C(p(r(i):r(i + 1) - 1)) = i;
end
end
