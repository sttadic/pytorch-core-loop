import torch

# BASIC TENSOR CREATION AND PROPERTIES
# create tensors
a = torch.tensor([1.0, 2.0, 3.0])        # default: float32, requires_grad=False
b = torch.zeros(2, 3)                    # 2x3 tensor filled with zeros
c = torch.randn(4, 4)                    # random normal values

# inspect
print("a:", a, "dtype:", a.dtype, "shape:", a.shape)
print("b shape:", b.shape, "device:", b.device)
print("c mean:", c.mean().item())

# REQUIRES_GRAD AND A TINY GRADIENTS
# create tensors that require gradients
x = torch.tensor([2.0, 3.0], requires_grad=True)  # leaf tensor with grad tracking
w = torch.tensor([0.5, -1.0], requires_grad=True)

# compute a simple scalar loss: L = (w·x)^2
dot = (w * x).sum()        # elementwise multiply then sum -> scalar
loss = dot ** 2            # scalar loss

# backward pass
loss.backward()            # populates x.grad and w.grad

print("dot:", dot.item())
print("loss:", loss.item())
print("x.grad:", x.grad)
print("w.grad:", w.grad)


# MOVING TENSORS TO GPU DEVICE SAFELY
# choose device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# create tensor on CPU then move to device
cpu_tensor = torch.arange(6).float().reshape(2, 3)   # CPU tensor
gpu_tensor = cpu_tensor.to(device)                  # moves to GPU if available

# or create directly on device
direct = torch.ones(2, 2, device=device)

print("cpu_tensor device:", cpu_tensor.device)
print("gpu_tensor device:", gpu_tensor.device)
print("direct device:", direct.device)

# SIMPLE OP ON DEVICE AND BACKWARD
# small example combining device movement and autograd
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True).to(device)
w = torch.tensor([0.1, 0.2, 0.3], requires_grad=True).to(device)

y = (w * x).sum()
y.backward()

print("y:", y.item())
print("w.grad (on device):", w.grad)
print("w.grad device:", w.grad.device)

