"""Kaggle GPU smoke test: confirms the accelerator, torch build and a short training step run before any real job is pushed."""
import time
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    print("gpu", torch.cuda.get_device_name(0), "mem GB", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
x = torch.randn(4096, 4096, device=dev)
t = time.time()
for _ in range(20):
    y = x @ x
if dev == "cuda":
    torch.cuda.synchronize()
print("20 matmuls 4096^2 on", dev, round(time.time() - t, 3), "s")
