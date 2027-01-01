# MagnetLoss-PyTorch

PyTorch implementation of the Magnet Loss for Deep Metric Learning, based on the following paper:

* [Metric Learning with Adaptive Density Discrimination](https://arxiv.org/abs/1511.05939) by Oren Rippel, Manohar Paluri, Piotr Dollar, Lubomir Bourdev from Facebook AI Research that was accepted into ICLR 2016.

## Table of Contents
* [How it works](#how-it-works)
* [Installation](#installation)
* [Training](#training)
* [Tests](#tests)
* [Docker GPU Training](#docker-gpu-training)
* [Results](#results)
* [Citing MagnetLoss-PyTorch](#citing-magnetloss-pytorch)

## How it works

* **Cluster index.** Every class is split into `K` clusters with k-means++ on the current embedding of the whole training set. The index is refreshed periodically (every epoch by default) with the network in eval mode.
* **Neighborhood sampling.** Each batch holds `M` clusters of `D` examples: a seed cluster sampled with probability proportional to its mean training loss, plus its `M - 1` nearest clusters of other classes (impostors). Examples are drawn uniformly within each cluster.
* **Loss.** With batch cluster means `mu` and `sigma^2 = 1/(MD - 1) * sum ||r - mu(r)||^2`, each example costs `{ -log( exp(-||r - mu(r)||^2 / (2 sigma^2) - alpha) / sum_{mu of other classes} exp(-||r - mu||^2 / (2 sigma^2)) ) }_+`, averaged over the batch (`magnet_loss/magnet_loss.py`).
* **Evaluation.** k-nearest-cluster (kNC) classification: an example gets the class with the largest softmax weight `exp(-||r - mu||^2 / (2 sigma^2))` among its `L` nearest cluster centroids, with `sigma^2` the running average of the training estimates (`magnet_loss/magnet_tools.py`).

## Installation

Requires Python 3.9 or newer and PyTorch 2.1 or newer (tested with Python 3.14, PyTorch 2.16 and torchvision 0.29). Training runs on CUDA, Apple Silicon (`mps`) or CPU; the device is picked automatically.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional extras: `pip install visdom` for live loss plots (`--visdom`), `pip install pytest` for the tests.

## Training

Train a LeNet-style ConvNet with a 2-D embedding on MNIST (the dataset downloads to `./data`):

```sh
python magnet_loss_test.py --mnist
```

This runs 15 epochs (14,070 iterations of 64 examples) and takes about 3.5 minutes on an Apple M5 Max. After every cluster index refresh it prints the mean loss and the kNC test error, and it writes to `runs/<name>/`:

* `embedding_<iteration>.png`: the test set embedding (when `--emb-dim 2`)
* `batch_losses.png`: the magnet loss per iteration
* `history.json`: test error and mean loss per refresh
* `checkpoint.pth.tar`: model weights, cluster centroids and `sigma^2`

Other datasets: `--fashionmnist` (LeNet) and `--cifar10` (VGG-16). Useful options (see `python magnet_loss_test.py --help`):

| Option | Default | Meaning |
|:--|:--|:--|
| `-m` | 8 | clusters per batch (seed + `M - 1` impostors) |
| `-d` | 8 | examples sampled per cluster |
| `-k` | 8 | k-means clusters per class |
| `--alpha` | 1.0 | cluster separation gap |
| `--emb-dim` | 2 | embedding dimension |
| `--eval-l` | 128 | nearest clusters used by the kNC classifier (the paper's value; capped at the number of clusters) |
| `--epochs` / `--max-steps` | 15 / none | training length |
| `--refresh-every` | one epoch | iterations between cluster index refreshes |
| `--lr` | 1e-4 | Adam learning rate |
| `--device` | auto | `cuda`, `mps` or `cpu` |

## Tests

```sh
python -m pytest tests
```

The tests compare the loss against a direct transcription of the paper's equation and check the batch builder (cluster layout, impostor selection, class bookkeeping, loss index) and the kNC classifier.

## Docker GPU Training

Requires Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```sh
docker build -t magnetloss .
./run_gpu_docker.sh magnetloss            # extra arguments are passed to magnet_loss_test.py
```

## Results
### MNIST

`python magnet_loss_test.py --mnist` (2-D embedding, M = D = K = 8, alpha = 1, Adam 1e-4, seed 0) on an Apple M5 Max:

| Iteration (epoch) | Mean magnet loss over the epoch | kNC test error (L = 128) |
|:--|:--:|:--:|
| 0 (before training) | | 71.87% |
| 938 (1) | 0.531 | 12.98% |
| 2,814 (3) | 0.332 | 14.41% |
| 4,690 (5) | 0.339 | 9.77% |
| 9,380 (10) | 0.101 | 5.00% |
| 14,070 (15) | 0.051 | 4.86% |

The 2-D embedding is a tight bottleneck (training-set kNC error 1.59%, 10-nearest-neighbor test error 4.41% on the same embedding). With a 16-D embedding, `python magnet_loss_test.py --mnist --emb-dim 16 --epochs 5` reaches 1.10% kNC test error in 70 seconds.

<img src="results/mnist_batch_losses.png" width="500">

The loss jumps briefly after every cluster index refresh, as the batches are then drawn from the new neighborhoods.

| Iteration | Test embedding |
|:------------:|:---------------:|
|0 | <img src="results/mnist_embedding_000000.png" width="300">|
|938 | <img src="results/mnist_embedding_000938.png" width="300">|
|2,814 | <img src="results/mnist_embedding_002814.png" width="300">|
|4,690 | <img src="results/mnist_embedding_004690.png" width="300">|
|9,380 | <img src="results/mnist_embedding_009380.png" width="300">|
|14,070 | <img src="results/mnist_embedding_014070.png" width="300">|

### On an NVIDIA GPU

The same commands on an RTX 5090 (CUDA 13.2, PyTorch 2.16, seed 0). Runs on CUDA and MPS do not follow identical trajectories, so the numbers differ slightly from the ones above.

| Command | Time | Final mean loss | kNC test error |
|:--|:--:|:--:|:--:|
| `--mnist` (2-D, 15 epochs) | 60 s | 0.077 | 4.97% |
| `--mnist --emb-dim 16` (15 epochs) | 43 s | 0.003 | 0.91% |
| `--cifar10 --emb-dim 16 --epochs 50 --num-workers 8` (VGG-16) | 391 s | 0.184 | 14.64% |

CIFAR-10 magnet loss per iteration (test error 77.20% before training, 71.87% after epoch 1, 21.52% after epoch 20, 14.64% after epoch 50):

<img src="results/cifar10_batch_losses.png" width="500">

### Citing MagnetLoss-PyTorch
If you use MagnetLoss-PyTorch in a scientific publication, I would appreciate references to the source code.

Biblatex entry:

```latex
@misc{MagnetLossPyTorch,
  author = {Thangarasa, Vithursan},
  title = {MagnetLoss-PyTorch},
  year = {2018},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/vithursant/MagnetLoss-PyTorch}}
}
```
