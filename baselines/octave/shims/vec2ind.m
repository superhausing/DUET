function ind = vec2ind(V)
% Shim for MATLAB NN-toolbox vec2ind: index of the max (the 1) in each column
[~, ind] = max(full(V), [], 1);
end
