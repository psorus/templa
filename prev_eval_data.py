import os
from glob import glob
import numpy as np

from sklearn.preprocessing import QuantileTransformer

pth="../cheat/data/A*.npz"
files=glob(pth)

def load_one(fn):
    f=np.load(fn)
    x,tx,ty=f['x'],f['tx'],f['ty']
    return x,tx,ty
def iter_data():
    for fn in files:
        if not "pageblocks" in fn.lower():continue
        x,tx,ty=load_one(fn)
        yield fn,x,tx,ty

def zero_pad_dim(x, dimension=100):
    if x.shape[1]<dimension:
        pad_width=dimension - x.shape[1]
        x=np.pad(x, ((0,0),(0,pad_width)), 'constant')
    return x
def zero_pad_len(x, seqlen=5000):
    if x.shape[0]<seqlen:
        pad_width=seqlen - x.shape[0]
        x=np.pad(x, ((0,pad_width),(0,0)), 'constant')
    return x
def duplicate_if_to_short(x, y, seqlen=5000):
    dex=np.arange(len(x))
    dex=np.random.choice(dex, size=seqlen, replace=True)
    x=x[dex]
    y=y[dex]
    return x,y

def normalize(x,y,tx,ty):
    #workon=np.concatenate((x,tx),axis=0)
    workon=x
    mn,std=np.mean(workon, axis=0), np.std(workon, axis=0)
    #if std<0.00001:
    #    std=0.00001
    #std vector like
    std[std<0.00001]=0.00001
    x=(x - mn)/std
    tx=(tx - mn)/std
    #clip to -100, 100
    x=np.clip(x, -100, 100)
    tx=np.clip(tx, -100, 100)
    return x,y,tx,ty

def quantile_normalize(x,y,tx,ty):
    qt=QuantileTransformer(output_distribution='normal', random_state=0)
    qt.fit(x)
    x=qt.transform(x)
    tx=qt.transform(tx)
    return x,y,tx,ty

def resize(x,y,tx,ty, seqlen=5000, dimension=100):
    x=x[:seqlen,:dimension]
    y=y[:seqlen]
    dex=np.arange(len(tx))
    np.random.shuffle(dex)
    dex=dex[:seqlen]
    tx=tx[dex][:,:dimension]
    ty=ty[dex]
    if x.shape[1]<dimension:
        x=zero_pad_dim(x, dimension)
    if tx.shape[1]<dimension:
        tx=zero_pad_dim(tx, dimension)
    if x.shape[0]<seqlen:
        #x=zero_pad_len(x, seqlen)
        x,y=duplicate_if_to_short(x, y, seqlen)
    if tx.shape[0]<seqlen:
        #tx=zero_pad_len(tx, seqlen)
        tx,ty=duplicate_if_to_short(tx, ty, seqlen)
    return x,y,tx,ty

def prep(x,y,tx,ty,seqlen=5000, dimension=100):
    x,y,tx,ty=normalize(x,y,tx,ty)
    x,y,tx,ty=quantile_normalize(x,y,tx,ty)
    x,y,tx,ty=resize(x,y,tx,ty, seqlen, dimension)
    return x,y,tx,ty


def iter_for_fomo(seqlen=5000, dimension=100):
    for fn,x,tx,ty in iter_data():
        y=np.zeros(len(x))
        x,y,tx,ty=prep(x,y,tx,ty,seqlen=seqlen,dimension=dimension)
        yield fn,x,y,tx,ty


