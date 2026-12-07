"""Uniform continuous two-dimensional XOR classification."""
import numpy as np
def generate(seed,n):
    rng=np.random.default_rng(seed); x=rng.uniform(-1,1,size=(n,2)).astype(np.float32)
    y=((x[:,0]*x[:,1])>0).astype(np.int64)
    return x,y
