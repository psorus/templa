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

from eval_data import iter_adbench

import os

import json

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

import pickle
if os.path.exists("quickbench.pkl"):
    with open("quickbench.pkl","rb") as f:
        data=pickle.load(f)
else:
    data=[zw for zw in tqdm(iter_adbench(),desc="Loading ADBENCH data")]
    with open("quickbench.pkl","wb") as f:
        pickle.dump(data,f)

def eval_model(model, quiet=True):
    times=0.0
    samples=0
    
    aucs=[]
    
    ut0=time()
    for fn, (x,tx,ty) in data:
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
        if not quiet:print(fn, ":", auc)#, f"{7/(1000*times/samples):2f} faster")
    
    script_time=time()-ut0
    

    return {"avg_auc": float(np.mean(aucs)),
            "time_per_sample_ms": 1000*times/samples,
            "time_per_sample_mus": 1000*1000*times/samples,
            "total_time_s": times,
            "script_time_s": script_time
            }


if __name__ == "__main__":
    #model=load_model()
    #model=create_model()


    pth="/home/simon.kluettermann/archon/ckpt/context5000.feat100.R500.inf-fullFalse.LTFalse.gen1tr1True.reuse100.E200.step100.bs8.lr0.001.emb256.hdim512.nhead4.nlayer4.ndevice1/seed0/best.ckpt"
    pth="/home/simon.kluettermann/archon/ckpt/context5000.feat100.R500.inf-fullFalse.LTFalse.gen1tr1True.reuse100.E200.step100.bs8.lr0.001.emb256.hdim512.nhead4.nlayer4.ndevice1/seed0/best-v1.ckpt"
    pth="/home/simon.kluettermann/simp/PFN40D/savepath/best.ckpt"
    #pth="/home/simon.kluettermann/simp/gamma_oGNN/savepath/best.ckpt"
    #pth="/home/simon.kluettermann/simp/gamma_short/savepath/best.ckpt"
    #pth="/home/simon.kluettermann/simp/gamma_seeded/savepath/best.ckpt"
    #pth="fomo"
    model=load_model(pth)
    model.to(device)
    model.eval()
    print(json.dumps(eval_model(model, quiet=False),indent=2))

    exit()

    from glob import glob
    files=glob("models/last/*.pth")
    for pth in files:
        model=load_model(pth)

        model.to(device)
        model.eval()
        print(pth)
        print(json.dumps(eval_model(model, quiet=True),indent=2))

