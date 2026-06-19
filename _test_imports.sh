#!/bin/bash
# Test importing Ovi modules
cd /workspace/ovi-mlx
export OVI_ROOT=/workspace/Ovi
.venv/bin/python -c "
import sys
sys.path.insert(0, '/workspace/Ovi')
from ovi.modules.model import Head as PTHead
print('PTHead imported OK')
from ovi.modules.model import WanLayerNorm
print('WanLayerNorm imported OK')
"
