import torch.nn as nn
import torch.nn.functional as F


class LeNet(nn.Module):
	"""Two-layer ConvNet for 28x28 grayscale images with a linear embedding head."""

	def __init__(self, emb_dim):
		super(LeNet, self).__init__()
		self.emb_dim = emb_dim
		self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2)
		self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2)
		self.emb = nn.Linear(64 * 7 * 7, self.emb_dim)

	def forward(self, x):
		x = F.max_pool2d(F.relu(self.conv1(x)), 2)
		x = F.max_pool2d(F.relu(self.conv2(x)), 2)
		features = x.flatten(1)
		embeddings = self.emb(features)
		return embeddings, features

	def name(self):
		return 'lenet-magnet'
