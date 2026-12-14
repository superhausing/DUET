function [U,labels,S,Sbar,kmseed_used] = lmv_x(X,y,H,alpha,kmseed)
% COPY of the official LMVSC lmv.m (sckangz/LMVSC), unchanged computations, with two additions:
%  (1) the k-means seed (hard-coded rand('twister',5489) in lmv.m) is a parameter `kmseed`
%      (default 5489 = official behaviour);
%  (2) the per-view anchor graphs S{j} and the stacked Sbar are returned for verification.
if nargin < 5, kmseed = 5489; end
nv=size(X,2);
num=size(X{1},1);
[r,~]=size(H{1});
k=length(unique(y));

Sbar=[];
options = optimset( 'Algorithm','interior-point-convex','Display','off');
for j=1:nv
A=2*alpha*eye(r)+2*H{j}*H{j}';
        A=(A+A')/2;
        B=X{j}';
Z = zeros(r, num);
parfor ji=1:num
     ff=-2*B(:,ji)'*H{j}';
Z(:,ji)=quadprog(A,ff',[],[],ones(1,r),1,zeros(r,1),ones(r,1),[],options);
end
S{j}=Z;
    Sbar=cat(1,Sbar,1/sqrt(nv)*S{j});
end

[U,Sig,V] = mySVD(Sbar',k);

rand('twister',kmseed)
labels=litekmeans(U, k, 'MaxIter', 100,'Replicates',10);
kmseed_used = kmseed;
