import torch
import torch.nn as nn
import torch.nn.functional as F

class MNISTClassifier(nn.Module):
  def __init__(self, input_ch = 1, embedding_dim = 128):
    super().__init__()
    self.conv1 = nn.Conv2d(input_ch, 32, 3, padding=1)
    self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
    self.pool = nn.MaxPool2d(2,2)

    self.embed = nn.LazyLinear(embedding_dim)
    self.classifier = nn.LazyLinear(10)
  def encode(self, x):
    x = self.pool(F.relu(self.conv1(x)))
    x = self.pool(F.relu(self.conv2(x)))
    x = torch.flatten(x, start_dim=1)
    features = self.embed(x)
    return features
  def forward(self, x):
    x = self.pool(F.relu(self.conv1(x)))
    x = self.pool(F.relu(self.conv2(x)))
    x = torch.flatten(x, start_dim=1)
    features = self.embed(x)
    logits = self.classifier(features)
    return features, logits
