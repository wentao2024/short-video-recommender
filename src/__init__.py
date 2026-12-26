import sys

import lightgbm  # noqa: F401
import torch

# On macOS, PyTorch and scikit-learn / LightGBM load separate copies of libomp, and using both
# with several threads in one process deadlocks or crashes. Loading LightGBM first and keeping
# PyTorch's CPU work on one thread avoids it. Training still runs on the GPU.
if sys.platform == "darwin":
    torch.set_num_threads(1)
