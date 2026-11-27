
import torch

print("Training Environment")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected Device:", device)

x = torch.randn(1000, 1000).to(device)
y = torch.randn(1000, 1000).to(device)

result = torch.matmul(x, y)

print("Matrix Multiplication Completed")
print("Result Shape:", result.shape)
