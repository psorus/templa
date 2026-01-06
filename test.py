import torch

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

from archon import TransformerModel, encoders, positional_encodings

from prev_eval_data import iter_for_fomo
from sklearn.metrics import roc_auc_score
import numpy as np
from time import time

from pyod.models.iforest import IForest
from tqdm import tqdm

from sklearn.preprocessing import QuantileTransformer
from archon.utils import normalize_data

from model import *
from model import model

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

model.to(device)
model.eval()

aucs=[]
oaucs=[]
times=[]
alt_aucs=[]

import pkg_resources
DATA_PATH = pkg_resources.resource_filename('adbench', 'datasets/')
dataset="27_PageBlocks"

datapth="/home/simon.kluettermann/fomo/dte/fomo/lib/python3.10/site-packages/adbench/datasets/Classical/27_PageBlocks.npz"

#lets do the dataprep manually

f=np.load(datapth)
X,y=f["X"],f["y"]

#their stupid version to get the exact values...but no f*** shuffle. So f*** stupid
#indices = np.arange(len(X))
#normal_indices = indices[y == 0]
#anomaly_indices = indices[y == 1]

#train_size = round((1 - 0.5) * normal_indices.size)
#train_indices, test_indices = normal_indices[:train_size], normal_indices[train_size:]
#test_indices = np.append(test_indices, anomaly_indices)

#X_train = X[train_indices]
#y_train = y[train_indices]
#X_test = X[test_indices]
#y_test = y[test_indices]


##my vers
normal=X[y==0]
abnormal=X[y==1]
normal_train, normal_test=train_test_split(normal, test_size=0.5, random_state=0)

X_train=normal_train
y_train=np.zeros(X_train.shape[0], dtype=int)
X_test=np.concatenate([normal_test, abnormal], axis=0)
y_test=np.concatenate([np.zeros(normal_test.shape[0], dtype=int), np.ones(abnormal.shape[0], dtype=int)], axis=0)
##end my vers


scaler=StandardScaler().fit(X_train)
X_train=scaler.transform(X_train)
X_test=scaler.transform(X_test)

data0={"X_train":X_train, "y_train":y_train, "X_test":X_test, "y_test":y_test}

#exit()





from hope.data_generator import DataGenerator
datagenerator=DataGenerator(seed=0, test_size=0.5, normal=True)
datagenerator.dataset=dataset

data=datagenerator.generator(la=0, max_size=50000)
#print(data)
#print("data test early",data["X_test"].shape)
#print("train test early",data["X_train"].shape)
#exit()


#for key in data0.keys():
#    print("Data key:", key, "Shape:", data0[key].shape,data[key].shape, np.mean(data0[key]),np.mean(data[key]))

#exit()

preprocess_transform="quantile"



def feature_scale(x, num_feature, rescale_with_sqrt=False):
    if rescale_with_sqrt:
        return x / (num_feature / max_feature_dim) ** (1 / 2)
    return x / (num_feature / max_feature_dim)

def pfn_inference_transform(eval_xs: np.ndarray, preprocess_transform: str, eval_position: int,
                            normalize_with_test: bool = False, rescale_with_sqrt: bool = False):
    """
    :param eval_xs: the inputs
    :param preprocess_transform: str, 'none', 'power', 'quantile', 'robust'
    :param eval_position: train-x <--eval_position---> test_x
    :param normalize_with_test: when perform (x-mean)/std, whether to include test_x
    :param rescale_with_sqrt: when rescale the features, whether to use "* sqrt(num-max-feat/num-used-feat)"
    """
    import warnings
    if len(eval_xs.shape) != 2:
        raise Exception(
            "Transforms only allow input of shape: (#sampled, #feat), but we have: {}".format(eval_xs.shape))

    num_feature = eval_xs.shape[-1]
    if num_feature > max_feature_dim:
        eval_xs = feature_subsampling(x=eval_xs, num_feature=num_feature)

    pt = QuantileTransformer(output_distribution="normal")

    eval_xs = torch.from_numpy(eval_xs)  # convert to torch
    eval_xs = normalize_data(eval_xs, normalize_positions=-1 if normalize_with_test else eval_position)
    # perform (x-mean)/std normalization
    eval_xs = eval_xs.cpu().numpy()  # convert back to numpy

    warnings.simplefilter('error')
    if preprocess_transform != 'none':
        print('feature preprocessing transform with {}'.format(preprocess_transform))
        pt.fit(eval_xs[0:eval_position,:])
        eval_xs=pt.transform(eval_xs)
    warnings.simplefilter('default')

    eval_xs = feature_scale(x=eval_xs, num_feature=eval_xs.shape[-1], rescale_with_sqrt=rescale_with_sqrt)
    if eval_xs.shape[-1] < max_feature_dim:
        eval_xs = np.concatenate([eval_xs, np.zeros(shape=(eval_xs.shape[0], max_feature_dim - num_feature))],
                                 axis=-1)
    return eval_xs





def add_feature_transform(x, eval_position):
    #if preprocess_transform is None:
    #    feature_dim = x.shape[-1]
    #    if feature_dim > max_feature_dim:
    #        if feature_truncation == 'projection':
    #            x = FT.feature_sparse_projection(x=x, num_feature=feature_dim)
    #        else:
    #            x = FT.feature_subsampling(x=x, num_feature=feature_dim)
    #    if feature_dim < max_feature_dim:
    #        x = FT.feature_padding(x=x, num_feature=feature_dim)
    #else:
    x = pfn_inference_transform(eval_xs=x, preprocess_transform=preprocess_transform,
                                       eval_position=eval_position,
                                       normalize_with_test=False, rescale_with_sqrt=False)
    return x
def make_train_test(data):
    x_train = data['X_train']
    y_train = data['y_train']

    x_test = data['X_test']
    y_test = data['y_test']

    #print("data test",x_test.shape)
    #exit()
    if x_train.shape[0] <= seq_len - 1:
        train_x = x_train
    else:
        train_sub_indices = np.random.choice(x_train.shape[0], seq_len - 1, replace=False)
        train_x = x_train[train_sub_indices]

    train_and_test = add_feature_transform(x=np.concatenate([train_x, x_test], axis=0),
                                           eval_position=len(train_x))

    train_x, x_test = train_and_test[:len(train_x), :], train_and_test[len(train_x):, :]

    test_in = x_test[y_test == 0]  # #inst, d
    test_out = x_test[y_test == 1]  # #inst, d

    train_x = torch.from_numpy(train_x).to(device).unsqueeze(1).float()
    test_in = torch.from_numpy(test_in).to(device).unsqueeze(0).float()
    test_out = torch.from_numpy(test_out).to(device).unsqueeze(0).float()

    print('train_x shape:', train_x.shape)

    # train_x: (seq_len-1, 1, d)
    # test_x: (1[seq-len], num_text_x[batch_size], d[#feat])
    return train_x, test_in, test_out

trainx, testin, testout = make_train_test(data)
print("Train x shape:", trainx.shape)
print("Test in shape:", testin.shape)
print("Test out shape:", testout.shape)

print(trainx)
print(np.mean(trainx.cpu().numpy()), np.min(trainx.cpu().numpy()), np.max(trainx.cpu().numpy()))


def predict(model,x,y,test, lty):
    #in x flip axis 0 and 1# really not sure why, but output of medusa "[200~python zero_shot_on_adbench.py train.apply_linear_transform=False train.gen_one_train_one=True prior.gmm.max_feature_dim=100 prior.gmm.max_model_dim=100 train.seed=0 train.num_R=500 test.seed=0 test.preprocess_transform='quantile'"
    #x=x.transpose(1, 0)
    y=None
    #test=test.transpose(1, 0)
    with torch.no_grad():
        logits=[]
        for i in tqdm(range(test.shape[1])):
            #print(x.shape, y, test.shape, test[:, i, :].unsqueeze(1).shape)
            #exit()
            #print(model(x,y,test[:,i,:].unsqueeze(1)).shape)
            #exit()
            logits.append(model(x, y, test[:, i, :].unsqueeze(1)).squeeze(1))
        logits=torch.stack(logits, dim=1)
        print("logitshape",logits.shape)
    return logits.cpu().numpy()[0,:lty, 1]

def predict2(model,x,y,test, lty):
    print("test.py",x.shape, test.shape)
    #exit()
    #x=x.transpose(1,0)
    y=None
    with torch.no_grad():
        logits=model(x,y,test.transpose(1,0))
    return logits.cpu().numpy()[:lty,0,1]


predin=predict2(model, trainx, None, testin, 1000000000)
predout=predict2(model, trainx, None, testout, 1000000000)
print("Pred in shape:", predin.shape, np.mean(predin), np.max(predin), np.min(predin))
print("Pred out shape:", predout.shape, np.mean(predout), np.max(predout), np.min(predout))

p=np.concatenate([predin, predout], axis=0)
labels=np.concatenate([np.zeros(predin.shape[0]), np.ones(predout.shape[0])], axis=0)

auc=roc_auc_score(labels, p)

print("AUC on test data:", auc)


exit()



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

