function [y_pred, info] = fmgm_core(X, y, knn, seed, A_ext, amult)
% FMGM demo.m pipeline as a function (used by fmgm_run.m and by the E7 wrapper). X: raw 1xV cell (n x d_v).
% Per-sample z-score (load_dataset.m), rand('twister',seed)/randn('state',seed), kmeans init of Y on view 1,
% hKM anchors (or A_ext{v}, m x d_v in the z-scored space), ConstructA_NP(knn), fmgm.
if nargin < 6 || isempty(amult), amult = 1; end
n = numel(y); num_clusters = numel(unique(y));
X = cellfun(@(Xv) (Xv - mean(Xv, 2)) ./ std(Xv, 0, 2), X, 'uni', 0);
for v = 1:numel(X), X{v}(~isfinite(X{v})) = 0; end
rand('twister', seed); randn('state', seed);
numanchors = round(sqrt(n * knn)); numanchors = 2 ^ round(log2(numanchors));
numanchors = round(numanchors * amult);
numanchors = min(numanchors, 2 ^ floor(log2(n - 1)));
Y_init = full(ind2vec(kmeans(X{1}, num_clusters)')');
Z = cell(size(X)); anchors_used = cell(size(X));
for v = 1:numel(X)
  Xv = X{v};
  if nargin >= 5 && ~isempty(A_ext)
    anchors = A_ext{v}';
  else
    hn = log2(numanchors);
    [~, anchors] = hKM(Xv', 1:n, hn, 1);
  end
  anchors_used{v} = anchors';
  Z{v} = ConstructA_NP(Xv', anchors, knn);
end
B = cellfun(@(Zv) full(Zv) ./ sqrt(full(sum(Zv))), Z, 'uni', 0);
B = cat(3, B{:});
B(~isfinite(B)) = 0;
[y_pred, coeff, obj] = fmgm(B, Y_init);
info.iters = numel(obj); info.alpha = coeff; info.numanchors = size(anchors_used{1}, 1); info.A = anchors_used;
end
