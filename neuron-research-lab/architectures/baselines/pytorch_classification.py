"""Small feedforward and linear classification baselines."""
from torch import nn

class FeedForwardClassifier(nn.Module):
    def __init__(self,input_dim=2,hidden_size=32,num_classes=2):
        super().__init__(); self.net=nn.Sequential(nn.Linear(input_dim,hidden_size),nn.ReLU(),nn.Linear(hidden_size,num_classes))
    def forward(self,x): return self.net(x)

class LinearClassifier(nn.Module):
    def __init__(self,input_dim=2,num_classes=2):
        super().__init__(); self.net=nn.Linear(input_dim,num_classes)
    def forward(self,x): return self.net(x)
