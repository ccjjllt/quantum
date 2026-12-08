import os, torch, jax, scipy
print("PID:", os.getpid())
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("JAX:", jax.__version__, "devices:", jax.devices())
print("SciPy:", scipy.__version__)
print("Files:", sorted(os.listdir("/content")))
