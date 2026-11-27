
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.randn(5, 5).to(device)

print("Inference Device:", device)
print("Input Tensor:")
print(x)
