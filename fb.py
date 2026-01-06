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

from eval_data import iter_repeat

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

same,impro,total=0,0,0
deltas=[]

for itr in iter_repeat(n=50):
    preds=[]
    indivs=[]
    t0=time()
    for fn, (x,tx,ty) in itr:
        #x,tx,ty=qq
        np.random.shuffle(x)
        x=torch.tensor(x).float().to(device).unsqueeze(0)
        tx=torch.tensor(tx).float().to(device).unsqueeze(0)
        pred=predict2(model, x, tx)
        preds.append(pred)
        samples+=len(ty)
        auc=roc_auc_score(ty, pred)
        indivs.append(auc)
    t1=time()
    times+=t1-t0
    pred=np.mean(preds,axis=0)
    auc=roc_auc_score(ty,pred)
    aucs.append(auc)
    mauc=np.mean(indivs)
    print(fn, ":", auc, mauc)#, f"{7/(1000*times/samples):2f} faster")
    total+=1
    if auc>mauc:
        impro+=1
    elif auc==mauc:
        same+=1
    deltas.append(auc-mauc)

print("total time", times)
print("time per sample", 1000*times/samples, "ms")
print("average auc",np.mean(aucs))

print("Improvement",impro, impro/total)
print("Same",same, same/total)
print("Decrease",(total-impro-same),(total-impro-same)/total)
print("Total",total)

print(np.mean(deltas),np.std(deltas),np.quantile(deltas,0.9),np.quantile(deltas,0.1),np.min(deltas),np.max(deltas))


