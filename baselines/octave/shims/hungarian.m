function [C, T] = hungarian(A)
% Shim: minimum-cost assignment (square A). Returns C with row C(j) assigned to column j,
% i.e. T = sum_j A(C(j), j) is minimal (same convention as Borlin's hungarian.m).
% Shortest augmenting path (e-maxx) O(n^3); index shift: column 0 / row 0 dummies -> index 1.
[n, m] = size(A);
if n ~= m, error('hungarian shim: square matrix required'); end
u = zeros(1, n + 1); v = zeros(1, m + 1); p = zeros(1, m + 1); way = zeros(1, m + 1);
for i = 1:n
  p(1) = i; j0 = 1;
  minv = inf(1, m + 1); used = false(1, m + 1);
  while true
    used(j0) = true; i0 = p(j0); delta = inf; j1 = 0;
    for j = 2:m + 1
      if ~used(j)
        cur = A(i0, j - 1) - u(i0 + 1) - v(j);
        if cur < minv(j), minv(j) = cur; way(j) = j0; end
        if minv(j) < delta, delta = minv(j); j1 = j; end
      end
    end
    for j = 1:m + 1
      if used(j)
        u(p(j) + 1) = u(p(j) + 1) + delta; v(j) = v(j) - delta;
      else
        minv(j) = minv(j) - delta;
      end
    end
    j0 = j1;
    if p(j0) == 0, break; end
  end
  while true
    j1 = way(j0); p(j0) = p(j1); j0 = j1;
    if j0 == 1, break; end
  end
end
C = p(2:end);
T = 0;
for j = 1:m, T = T + A(C(j), j); end
end
