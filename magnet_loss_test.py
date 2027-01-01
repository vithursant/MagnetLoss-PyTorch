"""Train a ConvNet with the magnet loss and evaluate it with the
k-nearest-cluster classifier of Rippel et al. (ICLR 2016).

    python magnet_loss_test.py --mnist
"""
import json
import os
import random
import time
from math import ceil

import numpy as np
import torch
from torch import optim

from datasets.load_dataset import load_dataset
from magnet_loss.magnet_loss import MagnetLoss
from magnet_loss.magnet_tools import ClusterBatchBuilder, compute_reps, magnet_error
from magnet_loss.utils import plot_embedding, plot_smooth
from models.lenet import LeNet
from models.vgg import VGG
from utils.average_meter import AverageMeter
from utils.train_settings import get_device, parse_settings, save_checkpoint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(dataset, emb_dim):
    if dataset == 'cifar10':
        return VGG(depth=16, num_classes=emb_dim)
    return LeNet(emb_dim)


def load_batch(dataset, indexes, device):
    """Stack the (transformed) images of ``indexes`` into one batch."""
    imgs = torch.stack([dataset[int(i)][0] for i in indexes])
    return imgs.to(device)


def evaluate(model, builder, trainset_eval, testset, test_labels, variance, args, device):
    """Refresh the cluster index on the current embedding and report the
    k-nearest-cluster test error with L = args.eval_l clusters."""
    train_reps = compute_reps(model, trainset_eval, args.eval_batch_size, device, args.num_workers)
    builder.update_clusters(train_reps)
    test_reps = compute_reps(model, testset, args.eval_batch_size, device, args.num_workers)
    err = magnet_error(test_reps, test_labels, builder.centroids, builder.centroid_labels(),
                       variance, args.eval_l)
    return err, train_reps, test_reps


def run_magnet_loss(argv=None):
    args = parse_settings(argv)
    set_seed(args.seed)
    device = get_device(args.device)
    m, d, k = args.m, args.d, args.k
    print(f"device: {device}  dataset: {args.dataset}  M={m} D={d} K={k} alpha={args.alpha} "
          f"emb_dim={args.emb_dim}")

    plotter = None
    if args.visdom:
        from visualizer.visualizer import VisdomLinePlotter
        plotter = VisdomLinePlotter(env_name=args.name)

    trainset, trainset_eval, testset = load_dataset(args.dataset, args.data_dir)
    train_labels = np.asarray(trainset.targets)
    test_labels = np.asarray(testset.targets)

    model = build_model(args.dataset, args.emb_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = MagnetLoss(alpha=args.alpha)

    batch_size = m * d
    steps_per_epoch = ceil(len(trainset) / batch_size)
    n_steps = args.max_steps if args.max_steps is not None else args.epochs * steps_per_epoch
    refresh_every = args.refresh_every or steps_per_epoch
    print(f"{n_steps} iterations of {batch_size} examples, cluster index refreshed every "
          f"{refresh_every} iterations")

    os.makedirs(args.out_dir, exist_ok=True)
    plots = not args.no_plots and args.emb_dim == 2

    # Initial cluster index on the untrained embedding
    builder = ClusterBatchBuilder(train_labels, k, m, d, seed=args.seed)
    train_reps = compute_reps(model, trainset_eval, args.eval_batch_size, device, args.num_workers)
    builder.update_clusters(train_reps)
    init_variance = float(((train_reps - builder.centroids[builder.assignments]) ** 2).sum()
                          / (len(train_reps) - 1))
    test_reps = compute_reps(model, testset, args.eval_batch_size, device, args.num_workers)
    init_err = magnet_error(test_reps, test_labels, builder.centroids, builder.centroid_labels(),
                            init_variance, args.eval_l)
    print(f"step      0: test error (kNC, L={args.eval_l}) {100 * init_err:.2f}% before training")
    if plots:
        plot_embedding(test_reps, test_labels, os.path.join(args.out_dir, 'embedding_000000.png'),
                       title='test embedding, iteration 0')

    # sigma^2 for evaluation: running average of the batch estimates (EMA)
    running_variance = None
    var_momentum = 0.99

    history = {'step': [0], 'test_error': [init_err], 'train_loss': [None]}
    batch_losses = []
    window = AverageMeter()
    model.train()
    start = time.time()

    for step in range(1, n_steps + 1):
        batch_example_inds, batch_class_inds = builder.gen_batch()
        img = load_batch(trainset, batch_example_inds, device)

        optimizer.zero_grad()
        output, _ = model(img)
        batch_loss, batch_example_losses, variance = criterion(output, batch_class_inds, m, d)
        batch_loss.backward()
        optimizer.step()

        # Update the loss index used to sample seed clusters
        builder.update_losses(batch_example_inds, batch_example_losses)

        loss_value = batch_loss.item()
        batch_losses.append(loss_value)
        window.update(loss_value)
        v = variance.item()
        running_variance = v if running_variance is None else \
            var_momentum * running_variance + (1 - var_momentum) * v

        if plotter is not None:
            plotter.plot('loss', 'train', step, loss_value)

        if step % args.log_every == 0:
            print(f"step {step:6d}/{n_steps}  loss {window.avg:.4f}  sigma^2 {running_variance:.4g}  "
                  f"({time.time() - start:.0f}s)")
            window.reset()

        if step % refresh_every == 0 or step == n_steps:
            err, train_reps, test_reps = evaluate(model, builder, trainset_eval, testset, test_labels,
                                                  running_variance, args, device)
            epoch_loss = float(np.mean(batch_losses[-refresh_every:]))
            history['step'].append(step)
            history['test_error'].append(err)
            history['train_loss'].append(epoch_loss)
            print(f"step {step:6d}: cluster index refreshed; mean loss {epoch_loss:.4f}, "
                  f"test error (kNC, L={args.eval_l}) {100 * err:.2f}%")
            if plots:
                plot_embedding(test_reps, test_labels,
                               os.path.join(args.out_dir, f'embedding_{step:06d}.png'),
                               title=f'test embedding, iteration {step}')

    # Plot loss curve and save the final model
    if not args.no_plots:
        plot_smooth(batch_losses, os.path.join(args.out_dir, 'batch_losses.png'))
    save_checkpoint({'state_dict': model.state_dict(),
                     'centroids': builder.centroids,
                     'centroid_labels': builder.centroid_labels(),
                     'variance': running_variance,
                     'args': vars(args)}, is_best=False, args=args)
    with open(os.path.join(args.out_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"done in {time.time() - start:.0f}s; final test error {100 * history['test_error'][-1]:.2f}%; "
          f"outputs in {args.out_dir}")
    return history


if __name__ == '__main__':
    run_magnet_loss()
