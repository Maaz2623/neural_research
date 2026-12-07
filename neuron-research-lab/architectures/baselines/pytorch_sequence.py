"""Trainable sequence baselines implemented with PyTorch modules."""
import torch
from torch import nn

class RecurrentBaseline(nn.Module):
    def __init__(self, vocab_size, hidden_size, cell="rnn", input_size=None):
        super().__init__()
        self.vocab_size, self.hidden_size, self.cell = vocab_size, hidden_size, cell
        self.embedding = nn.Embedding(vocab_size + 2, input_size or hidden_size)
        layer = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.recurrent = layer(input_size or hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens):
        h, _ = self.recurrent(self.embedding(tokens))
        return self.output(h)

class SmallTransformer(nn.Module):
    def __init__(self, vocab_size, hidden_size=64, heads=4, layers=2, max_length=256, dropout=0.0):
        super().__init__()
        if hidden_size % heads: raise ValueError("hidden_size must be divisible by heads")
        self.embedding = nn.Embedding(vocab_size + 2, hidden_size)
        self.position = nn.Embedding(max_length, hidden_size)
        block = nn.TransformerEncoderLayer(hidden_size, heads, hidden_size * 4, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Linear(hidden_size, vocab_size)
    def forward(self, tokens):
        length = tokens.shape[1]
        pos = torch.arange(length, device=tokens.device)
        x = self.embedding(tokens) + self.position(pos)[None, :, :]
        mask = torch.triu(torch.ones(length, length, device=tokens.device, dtype=torch.bool), diagonal=1)
        return self.output(self.encoder(x, mask=mask))

class SinusoidalTransformer(nn.Module):
    """Same small causal Transformer with fixed sinusoidal positions (V2)."""
    def __init__(self, vocab_size, hidden_size=64, heads=4, layers=2, dropout=0.0):
        super().__init__()
        if hidden_size % heads: raise ValueError("hidden_size must be divisible by heads")
        self.hidden_size=hidden_size
        self.embedding=nn.Embedding(vocab_size+2,hidden_size)
        block=nn.TransformerEncoderLayer(hidden_size,heads,hidden_size*4,dropout,batch_first=True,norm_first=True,activation="gelu")
        self.encoder=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.output=nn.Linear(hidden_size,vocab_size)
    def forward(self,tokens):
        length=tokens.shape[1]; device=tokens.device; dtype=self.embedding.weight.dtype
        pos=torch.arange(length,device=device,dtype=dtype).unsqueeze(1)
        div=torch.exp(torch.arange(0,self.hidden_size,2,device=device,dtype=dtype)*(-torch.log(torch.tensor(10000.0,device=device,dtype=dtype))/self.hidden_size))
        pe=torch.zeros(length,self.hidden_size,device=device,dtype=dtype)
        pe[:,0::2]=torch.sin(pos*div)
        pe[:,1::2]=torch.cos(pos*div[:pe[:,1::2].shape[1]])
        x=self.embedding(tokens)+pe.unsqueeze(0)
        mask=torch.triu(torch.ones(length,length,device=device,dtype=torch.bool),diagonal=1)
        return self.output(self.encoder(x,mask=mask))

class RelativeBiasTransformer(nn.Module):
    """Causal Transformer with learned clipped relative-position bias (V3)."""
    def __init__(self,vocab_size,hidden_size=64,heads=4,layers=1,max_distance=32,dropout=0.0):
        super().__init__()
        if hidden_size%heads: raise ValueError("hidden_size must be divisible by heads")
        self.heads=heads; self.max_distance=max_distance
        self.embedding=nn.Embedding(vocab_size+2,hidden_size)
        self.relative_bias=nn.Embedding(2*max_distance+1,heads)
        block=nn.TransformerEncoderLayer(hidden_size,heads,hidden_size*4,dropout,batch_first=True,norm_first=True,activation="gelu")
        self.encoder=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.output=nn.Linear(hidden_size,vocab_size)
    def forward(self,tokens):
        batch,length=tokens.shape; pos=torch.arange(length,device=tokens.device)
        rel=(pos[:,None]-pos[None,:]).clamp(-self.max_distance,self.max_distance)+self.max_distance
        bias=self.relative_bias(rel).permute(2,0,1)
        future=torch.triu(torch.ones(length,length,device=tokens.device,dtype=torch.bool),diagonal=1)
        bias=bias.masked_fill(future[None,:,:],float('-inf'))
        attn=bias[None,:,:,:].expand(batch,-1,-1,-1).reshape(batch*self.heads,length,length)
        return self.output(self.encoder(self.embedding(tokens),mask=attn))

def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
