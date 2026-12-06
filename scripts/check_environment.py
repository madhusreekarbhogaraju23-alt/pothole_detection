
import sys
import platform
import torch
import torchvision
import ultralytics
import cv2

print("========== SYSTEM INFORMATION ==========")

print("Python:", sys.version.split()[0])
print("Operating System:", platform.system())
print("Architecture:", platform.machine())

print("\n========== LIBRARY VERSIONS ==========")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Ultralytics:", ultralytics.__version__)
print("OpenCV:", cv2.__version__)

print("\n========== HARDWARE ACCELERATION ==========")

print("CUDA available:", torch.cuda.is_available())
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Selected device:", device)

print("\n========== COMPUTATION TEST ==========")

a = torch.rand(1000, 1000, device=device)
b = torch.rand(1000, 1000, device=device)

c = torch.matmul(a, b)

print("Result shape:", c.shape)
print("Computation device:", c.device)

print("\nENVIRONMENT VERIFICATION PASSED")
