"""RSN v0.1 reimplementation from the user-provided architecture summary."""
import math
import torch
from torch import nn

class RSNv01(nn.Module):
    """Candidate recurrent state is projected onto a soft mixture of concepts."""
    version="RSN-V0.1-REIMPLEMENTED"
    def __init__(self,input_dim,hidden_size,vocab_size,num_concepts=12):
        super().__init__();self.hidden_size=hidden_size
        self.candidate=nn.GRUCell(input_dim,hidden_size)
        self.concepts=nn.Parameter(torch.randn(num_concepts,hidden_size)*0.08)
        self.query=nn.Linear(hidden_size,hidden_size,bias=False)
        self.concept_to_state=nn.Linear(hidden_size,hidden_size)
        self.output=nn.Linear(hidden_size,vocab_size)
    def forward(self,x):
        batch,length,_=x.shape;state=x.new_zeros(batch,self.hidden_size);outputs=[]
        scale=1/math.sqrt(self.hidden_size)
        for t in range(length):
            candidate=self.candidate(x[:,t,:],state)
            weights=torch.softmax(self.query(candidate)@self.concepts.T*scale,dim=-1)
            selected=weights@self.concepts
            state=torch.tanh(self.concept_to_state(selected))
            outputs.append(self.output(state))
        return torch.stack(outputs,dim=1)
