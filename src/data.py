from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_cifar10_dataloaders(batch_size=64, num_workers=2):
    """
    Returns train and test DataLoaders for CIFAR-10.
    """

    # 1. Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),                      # converts HxWxC [0,255] -> CxHxW [0,1]
        transforms.Normalize((0.5, 0.5, 0.5),       # mean for each channel
                             (0.5, 0.5, 0.5))       # std for each channel
    ])

    # 2. Download datasets
    train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # 3. Wrap in DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,       # shuffle only for training
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader


def dataloader_sanity_check():
    """
    Loads one batch and prints shapes to confirm everything works.
    """
    train_loader, _ = get_cifar10_dataloaders(batch_size=8)

    images, labels = next(iter(train_loader))

    print("Batch image tensor shape:", images.shape)
    print("Batch label tensor shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)
