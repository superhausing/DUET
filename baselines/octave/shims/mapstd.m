function [Y, ps] = mapstd(X, ymean, ystd)
% Shim for MATLAB nnet mapstd: standardize each ROW of X to mean ymean, std ystd.
% Follows MATLAB semantics: std with N-1 normalization; rows with zero std get gain 1.
if nargin < 2, ymean = 0; end
if nargin < 3, ystd = 1; end
xmean = mean(X, 2);
xstd = std(X, 0, 2);
gain = ystd ./ xstd;
gain(~isfinite(gain)) = 1;
Y = (X - xmean) .* gain + ymean;
ps = struct('xmean', xmean, 'xstd', xstd, 'gain', gain, 'ymean', ymean, 'ystd', ystd);
end
