import torch

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

from archon import TransformerModel, encoders, positional_encodings

from prev_eval_data import iter_for_fomo
from sklearn.metrics import roc_auc_score
import numpy as np
from time import time

from pyod.models.iforest import IForest
from tqdm import tqdm


from model import model

model.to(device)
model.eval()

aucs=[]
oaucs=[]
times=[]
alt_aucs=[]


def predict(model,x,y,test, lty):
    #in x flip axis 0 and 1# really not sure why, but output of medusa "[200~python zero_shot_on_adbench.py train.apply_linear_transform=False train.gen_one_train_one=True prior.gmm.max_feature_dim=100 prior.gmm.max_model_dim=100 train.seed=0 train.num_R=500 test.seed=0 test.preprocess_transform='quantile'"
    x=x.transpose(1, 0)
    y=None
    #test=test.transpose(1, 0)
    with torch.no_grad():
        logits=[]
        for i in tqdm(range(test.shape[1])):
            #print(x.shape, y, test.shape, test[:, i, :].unsqueeze(1).shape)
            #exit()
            logits.append(model(x, y, test[:, i, :].unsqueeze(1)).squeeze(1))
        logits=torch.stack(logits, dim=1)
    return logits.cpu().numpy()[0,:lty, 1]

def predict2(model,x,y,test, lty):
    x=x.transpose(1,0)
    y=None
    with torch.no_grad():
        logits=model(x,y,test.transpose(1,0))
    return logits.cpu().numpy()[:lty,0,1]


for fn,x,y,tx,ty in iter_for_fomo():
    #if "census" in fn:continue
    #if "celeb" in fn:continue
    #print(fn)
    #print(x)
    #print(y)
    #print(tx)
    #print(ty)
    #print()
    #print(np.mean(x))
    #print(np.min(x))
    #print(np.max(x))
    #print(np.mean(np.abs(x)>5))

    #exit()
    #convert to torch, and add batchsize=1 dimension
    x=torch.tensor(x).float().to(device).unsqueeze(0)
    y=torch.tensor(y).float().to(device).unsqueeze(0)
    tx=torch.tensor(tx).float().to(device).unsqueeze(0)
    print(fn,x.shape,y.shape,tx.shape,ty.shape)
    t0=time()
    #with torch.no_grad():
    #    output=model(x,y,tx) #shape (1, 5000, 2)
    output=predict2(model,x,y,tx, len(ty))
    t1=time()
    times.append(t1-t0)
    #pred=output.squeeze(0).cpu().numpy()[:len(ty),1] #shape (5000, 2)
    #print(output.shape)
    #exit()
    #pred=output[0,:len(ty),1] #shape (5000, 2)
    pred=output#[:len(ty),0,1]
    #output2=predict(model,x,y,tx, len(ty))
    auc=roc_auc_score(ty, pred)
    auc2=-1
    #auc2=roc_auc_score(ty, output2)


    print(output.shape)
    print("AUC:", auc,auc2, "Time taken (s):", t1-t0)
    aucs.append(auc)
    oaucs.append(auc if auc>0.5 else 1.0 - auc)

    clf=IForest()
    clf.fit(x.squeeze(0).cpu().numpy())
    alt_pred=clf.decision_function(tx.squeeze(0).cpu().numpy())
    alt_auc=roc_auc_score(ty, alt_pred[:len(ty)])
    alt_aucs.append(alt_auc)
    print("alt AUC:", alt_auc)


    #exit()


print("Mean AUC over all eval data:", np.mean(aucs))
print("Mean time per sample (s):", np.mean(times))
print("Mean optimal AUC over all eval data:", np.mean(oaucs))
print("Mean alt AUC over all eval data:", np.mean(alt_aucs))

exit()

#check what the input size should be and what the output size is
batch_size=8
dummy_input = torch.randn(batch_size, seq_len, num_features).to(device)
dummy_labels = torch.zeros(batch_size, seq_len).float().to(device)  # or any dummy labels


model.to(device)
model.eval()
with torch.no_grad():
    #output = model((dummy_input, dummy_labels, dummy_input))  # pass as tuple
    output = model(dummy_input, dummy_labels, dummy_input)  # pass as tuple
print("dummy input shape:", dummy_input.shape, "dummy labels shape:", dummy_labels.shape)
print("model output shape:", output.shape)

print("Output:")
print(output)

