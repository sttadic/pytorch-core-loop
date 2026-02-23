import torch

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def tensor_demo():
    a = torch.tensor([1.0, 2.0, 3.0])
    print("a:", a, "device:", a.device)

def autograd_demo():
    # Initialize input tensor x with required gradients
    x = torch.tensor([2.0, 3.0], requires_grad=True)

    # Initialize weights tensor w with required gradients
    w = torch.tensor([0.5, -1.0], requires_grad=True)

    # Compute the dot product of w and x, then square the result for the loss
    dot_product = (w * x).sum()
    loss = dot_product ** 2

    # Backpropagate to compute gradients
    loss.backward()

    # Print the gradient of w
    print("Gradient of w:", w.grad)

