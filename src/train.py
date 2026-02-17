from utils import get_device, tensor_demo, autograd_demo
from data import dataloader_sanity_check

def main():
    device = get_device()
    print("Device:", device)
    tensor_demo()
    autograd_demo()
    print("Running DataLoader sanity check...")
    dataloader_sanity_check()


if __name__ == "__main__":
    main()