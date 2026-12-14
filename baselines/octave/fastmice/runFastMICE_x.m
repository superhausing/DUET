%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                       %
% This is the source code for the FastMICE algorithm, which is proposed %
% in the following paper:                                               %
%                                                                       %
% Dong Huang, Chang-Dong Wang, Jian-Huang Lai.                          %
% Fast Multi-view Clustering via Ensembles: Towards Scalability,        %
% Superiority, and Simplicity.                                          %
% IEEE Transactions on Knowledge and Data Engineering, accepted, 2023.  %
%                                                                       %
% The code has been tested in Matlab R2019b on a PC with Windows 10.    %
%                                                                       %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function Label = runFastMICE_x(fea, trueK, Msize, p, Knn, distance, seed)
% COPY of the official runFastMICE.m (huangdonghere/FastMICE, TKDE 2023). Changes [x]:
%  [x] seed: rand('twister',seed) at the start; the clock-based re-seeding inside the ensemble generation is
%      removed (FastMICE_EnsembleGeneration_x), so a run is a deterministic function of the seed;
%  [x] calls FastMICE_EnsembleGeneration_x; console output suppressed.
rand('twister', seed); randn('state', seed);                           % [x]
% Huang Dong. Mar. 7, 2022.

if nargin < 3
    distance = 'euclidean';
end
if nargin < 3
    Knn = 5;
end
if nargin < 3
    p = 1000;
end
if nargin < 3
    Msize = 20;
end


lowerFeatureRatio = 0.2;   % Minimum ratio of feature sampling
upperFeatureRatio = 0.8;   % Maximum ratio of feature sampling

% Msize = 20; % Number of base clusterings
% p = 1000;   % Total number of anchors in a view group
% Knn = 5;    % Total number of nearest neighbors in a view group
% For text dataset, the Cosine distance is suggested.
% distance = 'cosine'; 

lowerK = 1; % The minimum number of clusters in a base clustering is lowerK * trueK
upperK = 2; % Maximum number of clusters in a base clustering

nView = length(fea);
N = size(fea{1},1);

% The number of anchors cannot exceed the number of instances.
if p > N
    p = N; 
end
    
%% Generate base clusterins
minK = lowerK*trueK;
maxK = upperK*trueK;
% tic1 = tic;
% [x] disp(['.']);
% [x] disp(['Start generating ', num2str(Msize), ' base clusterings via view-sharing bipartite graphs... ']);
% [x] disp(['.']);
IDX = FastMICE_EnsembleGeneration_x(fea, Msize, p, Knn, minK, maxK,lowerFeatureRatio,upperFeatureRatio,distance);
% [x] disp(['.']);
% [x] disp(['Ensemble generation completed.']);
% toc(tic1);

% tic2 = tic;
% [x] disp(['.']);
% [x] disp(['Start multi-view consensus function ... ']);
ticCon = tic;
Label = FastMICE_ConsensusFunction(IDX,trueK,20,5);
% [x] disp(['.']);
% [x] toc(ticCon);
% [x] disp(['Multi-view consensus functoin completed.']);
% toc(tic2);        
