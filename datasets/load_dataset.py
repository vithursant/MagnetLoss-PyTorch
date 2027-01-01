from torchvision import transforms
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST


def load_dataset(name, root='./data'):
    """Load a dataset.

    Returns:
        trainset: training set with the training transform (augmentation for
            CIFAR-10), used to build the magnet-loss batches.
        trainset_eval: the same training images with the test transform, used
            to compute the embedding for the cluster index.
        testset: test set with the test transform.
    """
    if name == 'mnist':
        transform = transforms.ToTensor()
        trainset = MNIST(root, train=True, transform=transform, download=True)
        trainset_eval = trainset
        testset = MNIST(root, train=False, transform=transform, download=True)

    elif name == 'fashionmnist':
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.2860,), (0.3530,))])
        trainset = FashionMNIST(root, train=True, transform=transform, download=True)
        trainset_eval = trainset
        testset = FashionMNIST(root, train=False, transform=transform, download=True)

    elif name == 'cifar10':
        normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        transform_test = transforms.Compose([transforms.ToTensor(), normalize])
        trainset = CIFAR10(root, train=True, transform=transform_train, download=True)
        trainset_eval = CIFAR10(root, train=True, transform=transform_test, download=True)
        testset = CIFAR10(root, train=False, transform=transform_test, download=True)

    else:
        raise ValueError(f"unknown dataset {name!r}")

    return trainset, trainset_eval, testset
