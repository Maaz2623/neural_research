"""Trainable sequence baselines for event-encoded relational streams."""
import torch
from torch import nn
class StreamRNN(nn.Module):
    def __init__(self,input_dim,hidden_size,vocab_size,cell='rnn'):
        super().__init__();self.recurrent={'rnn':nn.RNN,'gru':nn.GRU,'lstm':nn.LSTM}[cell](input_dim,hidden_size,batch_first=True);self.output=nn.Linear(hidden_size,vocab_size)
    def forward(self,x):
        h,_=self.recurrent(x);return self.output(h)
def count_parameters(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)
