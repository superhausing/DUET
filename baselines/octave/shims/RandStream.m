classdef RandStream < handle
  % Minimal shim so that `stream = RandStream.getGlobalStream; reset(stream);` runs in Octave.
  % reset() re-seeds Octave's Mersenne twister deterministically (cannot match MATLAB's stream).
  methods (Static)
    function s = getGlobalStream()
      s = RandStream();
    end
  end
  methods
    function reset(obj)
      rand('twister', 5489); randn('state', 5489);
    end
  end
end
