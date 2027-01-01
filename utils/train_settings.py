import argparse
import os
import shutil

import torch


def parse_settings(argv=None):
    """Training settings."""
    parser = argparse.ArgumentParser(description='PyTorch Magnet Loss')

    data = parser.add_argument_group('dataset')
    data.add_argument('--dataset', choices=['mnist', 'fashionmnist', 'cifar10'], default=None,
                      help='dataset to train on (default: mnist)')
    data.add_argument('--mnist', dest='dataset', action='store_const', const='mnist',
                      help='shortcut for --dataset mnist')
    data.add_argument('--fashionmnist', dest='dataset', action='store_const', const='fashionmnist',
                      help='shortcut for --dataset fashionmnist')
    data.add_argument('--cifar10', dest='dataset', action='store_const', const='cifar10',
                      help='shortcut for --dataset cifar10')
    data.add_argument('--data-dir', default='./data', help='where datasets are downloaded')

    magnet = parser.add_argument_group('magnet loss')
    magnet.add_argument('-m', '--clusters-per-batch', dest='m', type=int, default=8,
                        help='M: clusters per batch, seed cluster + M-1 impostors (default: 8)')
    magnet.add_argument('-d', '--examples-per-cluster', dest='d', type=int, default=8,
                        help='D: examples sampled from each cluster (default: 8)')
    magnet.add_argument('-k', '--clusters-per-class', dest='k', type=int, default=8,
                        help='K: k-means clusters per class (default: 8)')
    magnet.add_argument('--alpha', type=float, default=1.0,
                        help='cluster separation gap (default: 1.0)')
    magnet.add_argument('--emb-dim', type=int, default=2,
                        help='embedding dimension; 2 enables embedding plots (default: 2)')
    magnet.add_argument('--eval-l', type=int, default=128,
                        help='L: nearest clusters used by the magnet classifier, as in the paper (default: 128, capped at the number of clusters)')
    magnet.add_argument('--refresh-every', type=int, default=None,
                        help='iterations between cluster index refreshes (default: one epoch)')

    train = parser.add_argument_group('training')
    train.add_argument('--epochs', type=int, default=15,
                       help='epochs of m*d-example batches to train (default: 15)')
    train.add_argument('--max-steps', type=int, default=None,
                       help='stop after this many iterations (overrides --epochs)')
    train.add_argument('--lr', type=float, default=1e-4, help='Adam learning rate (default: 1e-4)')
    train.add_argument('--device', default='auto',
                       help="'auto' (cuda, then mps, then cpu), 'cuda', 'mps' or 'cpu'")
    train.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    train.add_argument('--eval-batch-size', type=int, default=1000,
                       help='batch size for embedding and evaluation passes (default: 1000)')
    train.add_argument('--num-workers', type=int, default=0,
                       help='DataLoader workers for embedding passes (default: 0)')
    train.add_argument('--log-every', type=int, default=200,
                       help='iterations between loss printouts (default: 200)')

    out = parser.add_argument_group('output')
    out.add_argument('--name', default='MagnetLoss', type=str, help='name of experiment')
    out.add_argument('--out-dir', default=None,
                     help='where plots and checkpoints go (default: runs/<name>)')
    out.add_argument('--no-plots', action='store_true', help='skip embedding and loss plots')
    out.add_argument('--visdom', action='store_true', help='also log the loss to a visdom server')

    legacy = parser.add_argument_group('ignored, kept so older commands still run')
    legacy.add_argument('--magnet-loss', action='store_true', help=argparse.SUPPRESS)
    legacy.add_argument('--batch-size', type=int, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    if args.dataset is None:
        args.dataset = 'mnist'
    if args.batch_size is not None and args.batch_size != args.m * args.d:
        print(f"note: --batch-size is ignored; the magnet batch size is m * d = {args.m * args.d}")
    if args.out_dir is None:
        args.out_dir = os.path.join('runs', args.name)
    return args


def get_device(name='auto'):
    """Resolve a device name, falling back to CPU when the accelerator is missing."""
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        return torch.device('cpu')
    if name == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        return torch.device('cpu')
    return torch.device(name)


def save_checkpoint(state, is_best, args, filename='checkpoint.pth.tar'):
    """Saves checkpoint to ``args.out_dir``."""
    directory = args.out_dir
    os.makedirs(directory, exist_ok=True)

    filename = os.path.join(directory, filename)
    torch.save(state, filename)

    if is_best:
        shutil.copyfile(filename, os.path.join(directory, 'model_best.pth.tar'))
