"""Generates the seeded FastMICE copies from the official huangdonghere/FastMICE files (asserted replacements)."""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*3)))
import io, re
R = (WS + "/ext/huangdonghere_FastMICE/")
O = (WS + "/baselines/octave/fastmice/")
def load(f):
    return io.open(R + f, encoding='latin-1').read().replace('\r\n', '\n')
# --- runFastMICE -> runFastMICE_x(fea, trueK, Msize, p, Knn, distance, seed)
s = load('runFastMICE.m')
old = "function Label = runFastMICE(fea, trueK, Msize, p, Knn, distance)"
assert s.count(old) == 1
s = s.replace(old, """function Label = runFastMICE_x(fea, trueK, Msize, p, Knn, distance, seed)
% COPY of the official runFastMICE.m (huangdonghere/FastMICE, TKDE 2023). Changes [x]:
%  [x] seed: rand('twister',seed) at the start; the clock-based re-seeding inside the ensemble generation is
%      removed (FastMICE_EnsembleGeneration_x), so a run is a deterministic function of the seed;
%  [x] calls FastMICE_EnsembleGeneration_x; console output suppressed.
rand('twister', seed); randn('state', seed);                           % [x]""")
assert s.count("IDX = FastMICE_EnsembleGeneration(") == 1
s = s.replace("IDX = FastMICE_EnsembleGeneration(", "IDX = FastMICE_EnsembleGeneration_x(")
s = re.sub(r"\ndisp\(\[(.*?)\]\);", r"\n% [x] disp([\1]);", s)
s = s.replace("toc(ticCon);", "% [x] toc(ticCon);")
io.open(O + 'runFastMICE_x.m', 'w').write(s)
# --- FastMICE_EnsembleGeneration -> _x: remove clock re-seeding
s = load('FastMICE_EnsembleGeneration.m')
old = "function members = FastMICE_EnsembleGeneration("
assert s.count(old) == 1
s = s.replace(old, "function members = FastMICE_EnsembleGeneration_x(")
n_clock = s.count("rand('state',sum(100*clock)*rand(1));")
assert n_clock == 6, n_clock
s = s.replace("rand('state',sum(100*clock)*rand(1));", "% [x] removed clock re-seed: rand('state',sum(100*clock)*rand(1));")
assert s.count("    toc(tic1);") == 1
s = s.replace("    toc(tic1);", "    % [x] toc(tic1);")
io.open(O + 'FastMICE_EnsembleGeneration_x.m', 'w').write(s)
print('written; clock re-seeds removed:', n_clock)
