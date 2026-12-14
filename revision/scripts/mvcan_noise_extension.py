"""Two prespecified original noise-suite tasks: image features and sparse text.
Use the same official MVCAN architecture/training defaults and full ten-seed protocol.
"""
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[2]
from mvcan_noise import run
for name in ['MSRCv1','BBCSport']:
 for noise_views in [0,1,2]:run(name,noise_views)
