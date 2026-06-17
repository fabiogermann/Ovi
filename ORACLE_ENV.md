# Oracle / PyTorch environment

The model-based oracle tiers (pt_oracle.py, beyond RoPE Tier-1) require PyTorch.
A CPU PyTorch venv is installed at `/workspace/ovi-mlx/.venv`.

**Run the oracle with the venv python, NOT bare `python3`:**

    /workspace/ovi-mlx/.venv/bin/python tools/pt_oracle.py <args>

Or activate first:

    source /workspace/ovi-mlx/.venv/bin/activate
    python tools/pt_oracle.py <args>

Installed: torch==2.6.0+cpu, numpy, einops, safetensors (Python 3.13, CPU-only).
Note: bare `python3` is the system interpreter and does NOT have torch.
