from utils import get_device, tensor_demo, autograd_demo
from data import dataloader_sanity_check
from model import SimpleCNN, model_sanity_check

def main():
    device = get_device()
    print("Device:", device)
    tensor_demo()
    autograd_demo()
    print("\nRunning DataLoader sanity check...")
    dataloader_sanity_check()
    print("\nRunning model sanity check...")
    model_sanity_check(device)

if __name__ == "__main__":
    main()