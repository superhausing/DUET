function Z = pagemtimes(X, varargin)
% Shim for MATLAB pagemtimes (R2020b), 3-D arrays, page broadcasting when one side has 1 page.
% Forms: pagemtimes(X,Y) or pagemtimes(X,transpX,Y,transpY) with 'none'|'transpose'|'ctranspose'
if numel(varargin) == 1
  tX = 'none'; Y = varargin{1}; tY = 'none';
else
  tX = varargin{1}; Y = varargin{2}; tY = varargin{3};
end
pX = size(X, 3); pY = size(Y, 3); P = max(pX, pY);
for p = 1:P
  A = X(:, :, min(p, pX)); B = Y(:, :, min(p, pY));
  if strcmpi(tX, 'transpose'), A = A.'; elseif strcmpi(tX, 'ctranspose'), A = A'; end
  if strcmpi(tY, 'transpose'), B = B.'; elseif strcmpi(tY, 'ctranspose'), B = B'; end
  C = A * B;
  if p == 1, Z = zeros(size(C, 1), size(C, 2), P); end
  Z(:, :, p) = full(C);
end
end
