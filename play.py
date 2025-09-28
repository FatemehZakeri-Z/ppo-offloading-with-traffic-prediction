import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.version)  # This should print the CUDA version PyTorch was built with
print(torch.cuda.is_available())  # Should return True if GPU is available


