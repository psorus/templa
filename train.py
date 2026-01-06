import torch
from torch import nn

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

from config import *
from model import create_model
from generate_data import generate_batch

from sklearn.model_selection import train_test_split
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import wandb

from time import time
import os

from adbench import eval_model

learning_rate=0.001
num_epochs=200
batch_size=8
batch_count=1000
validation_size=batch_count*batch_size//4
save_path="models/01/"

data_hyper={
    "feature_dim":[5,max_feature_dim],
    "delta":[-0.1,0.1],
    "max_mean":[2.0,5.0],
    "min_variance_scale":0.25,
    "max_variance_scale":2.0,
    "min_variance_uniformity":0.1,
    "max_variance_uniformity":1.0,
    }


os.makedirs(save_path, exist_ok=True)



wandb.init(
    project="tmpla",
    name="01",
    config={
        "learning_rate": learning_rate,
        "epochs": num_epochs,
        "batch_size": batch_size,
        "batch_count": batch_count,
        "validation_size": validation_size,
        "save_path": save_path,
        "data_hyper": data_hyper,
    }
)






model=create_model().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()
model.train()
wandb.watch(model, log="all", log_freq=500)

def prep_data(X,Xa, test_size=0.5):
    #indices=np.random.permutation(X.size(0))
    indices=torch.randperm(X.size(1))

    train_ind, test_ind=train_test_split(indices, test_size=test_size, random_state=42)
    train_X, test_X= X[:,train_ind], X[:,test_ind]

    train=train_X
    train_Y=None
    #concat test_X, Xa
    test=torch.cat([test_X, Xa], dim=1)
    test_Y=torch.cat([torch.zeros((test_X.size(0),test_X.size(1)), dtype=Xa.dtype), torch.ones((Xa.size(0),Xa.size(1)), dtype=Xa.dtype)], dim=1).to(device)
    #onehot encode test_Y
    #test_Y=torch.nn.functional.one_hot(test_Y.long(), num_classes=2)
    test_Y=test_Y.long()

    return train, train_Y, test, test_Y

def save_model(model, name):
    torch.save(model.state_dict(), name)

#create validation dataset
FullValX,FullValXa=generate_batch(count=validation_size, samples=seq_len, max_feature_dim=max_feature_dim, device="cpu", **data_hyper)
val_train, val_train_Y, val_test, val_test_Y=prep_data(FullValX.to(device), FullValXa.to(device))



best_train_loss=float('inf')
best_val_loss=float('inf')
best_val_auc=-1.0
for epoch in range(num_epochs):

    t0=time()
    FullX, FullXa = generate_batch(count=batch_size*batch_count, samples=seq_len,  device="cpu", **data_hyper)
    FullX, FullXa = FullX.to(device), FullXa.to(device)
    data_time=time()-t0
   
    t0=time()
    losses=[]
    for batch in tqdm(range(batch_count), desc=f"Epoch {epoch+1}/{num_epochs}"):
        X=FullX[batch*batch_size:(batch+1)*batch_size]
        Xa=FullXa[batch*batch_size:(batch+1)*batch_size]
    
        train, train_Y, test, test_Y=prep_data(X,Xa)
    
        #print("INPUT", train.shape, test.shape)
    
        optimizer.zero_grad()
        #outputs = model(train, train_Y, test)
        outputs = model(train.transpose(1,0), train_Y, test.transpose(1,0)).transpose(1,0)
        #print("OUTPUT", outputs.shape, test_Y.shape)
        #print("OUTPU", outputs[0,:5,:], test_Y[0,:5])

        output_view=outputs.reshape(-1, outputs.size(-1))
        target_view=test_Y.reshape(-1)
    
        #print(output_view.shape, target_view.shape)
        #loss = criterion(outputs, test_Y.float())
        loss = criterion(output_view, target_view)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    train_time=time()-t0

    t0=time()
    #calculate validation loss
    with torch.no_grad():
        val_loss=0.0
        val_auc=0.0
        for i in tqdm(range(validation_size), desc="Validating"):
            val_outputs = model(val_train[i].unsqueeze(0).transpose(1,0), val_train_Y, val_test[i].unsqueeze(0).transpose(1,0)).transpose(1,0)
            #print(val_outputs.shape, val_test_Y[i].unsqueeze(0).shape)
            val_outputs_view=val_outputs.reshape(-1, val_outputs.size(-1))
            target_view=val_test_Y[i].unsqueeze(0).reshape(-1)
            #print(val_outputs_view.shape, target_view.shape)

            val_loss += criterion(val_outputs_view, target_view).item()
            #print(val_outputs_view.detach().cpu().numpy()[:,1][:20], target_view.detach().cpu().numpy()[:20])
            val_auc += roc_auc_score(target_view.detach().cpu().long().numpy(),val_outputs_view.detach().cpu().numpy()[:,1])
        val_loss /= validation_size
        val_auc /= validation_size
    val_time=time()-t0

    train_loss=np.mean(losses)

    adbench=eval_model(model)
    total_time=data_time+train_time+val_time

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}, Adbench: {adbench["avg_auc"]:.4f}')
    wandb.log({
        "epoch": epoch+1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_auc": val_auc,
        "z_data_time": data_time,
        "z_train_time": train_time,
        "z_val_time": val_time,
        "total_time": total_time,
        "adbench_auc": adbench['avg_auc'],
        "adbench_time_mus": adbench['time_per_sample_mus'],
    })

    save_model(model, os.path.join(save_path, "last.pth"))
    if val_auc > best_val_auc:
        best_val_auc=val_auc
        save_model(model, os.path.join(save_path, "best_auc.pth"))
    if val_loss < best_val_loss:
        best_val_loss=val_loss
        save_model(model, os.path.join(save_path, "best_loss.pth"))
    if train_loss < best_train_loss:
        best_train_loss=train_loss
        save_model(model, os.path.join(save_path, "best_train.pth"))






wandb.finish()





