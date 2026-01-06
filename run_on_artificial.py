import torch

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

from sklearn.metrics import roc_auc_score
import numpy as np
from time import time, sleep

from pyod.models.iforest import IForest
from tqdm import tqdm

from sklearn.preprocessing import QuantileTransformer
from archon.utils import normalize_data

from config import *
from model import load_model, create_model

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from eval_data import iter_artificial
#from generate_data import generate_batch
from square_data import generate_batch

import os

model=load_model()
#model=create_model()

model.to(device)
model.eval()

def predict(model,x,test):
    """fomo like slow evaluation"""
    #in x flip axis 0 and 1# really not sure why, but output of medusa "[200~python zero_shot_on_adbench.py train.apply_linear_transform=False train.gen_one_train_one=True prior.gmm.max_feature_dim=100 prior.gmm.max_model_dim=100 train.seed=0 train.num_R=500 test.seed=0 test.preprocess_transform='quantile'"
    x=x.transpose(1, 0)
    y=None
    with torch.no_grad():
        logits=[]
        for i in tqdm(range(test.shape[1])):
            logits.append(model(x, y, test[:, i, :].unsqueeze(1)).squeeze(1))
        logits=torch.stack(logits, dim=1)
    return logits.cpu().numpy()[0,:, 1]

def predict2(model,x,test):
    """faster evaluation"""
    x=x.transpose(1,0)
    y=None
    with torch.no_grad():
        logits=model(x,y,test.transpose(1,0))
    return logits.cpu().numpy()[:,0,1]

times=0.0
samples=0

aucs=[]

for fn, (x,tx,ty) in iter_artificial(lambda: generate_batch(10, samples=5000, feature_dim=200, delta=0.1,device='cpu', max_components=100)):
    x=torch.tensor(x).float().to(device).unsqueeze(0)
    tx=torch.tensor(tx).float().to(device).unsqueeze(0)
    t0=time()
    pred=predict2(model, x, tx)
    t1=time()
    times+=t1-t0
    samples+=len(ty)
    auc=roc_auc_score(ty, pred)
    aucs.append(auc)
    #pred_alt=predict(model, x, tx)
    #auc_alt=roc_auc_score(ty, pred_alt)
    #print(os.path.basename(fn), ":", auc, auc_alt)
    print(fn, ":", auc)#, f"{7/(1000*times/samples):2f} faster")

print("total time", times)
print("time per sample", 1000*times/samples, "ms")
print("average auc",np.mean(aucs))



