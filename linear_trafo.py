import numpy as np
import torch

from tqdm import tqdm

from generate_data import lin_tuple, log_tuple, zero_pad

sigma_min=0.1
sigma_max=10.0

def random_trafo(feature_dim):
    Q1, _ = np.linalg.qr(np.random.randn(feature_dim, feature_dim))
    Q2, _ = np.linalg.qr(np.random.randn(feature_dim, feature_dim))

    # Random singular values in [sigma_min, sigma_max]
    s = np.random.uniform(low=sigma_min, high=sigma_max, size=(feature_dim,))
    if np.random.rand() > 0.5:
        s =- s
    S = np.diag(s)

    # Construct matrix
    A = Q1 @ S @ Q2
    return A

def generate_dataset(func, feature_dim, max_feature_dim=None, sigma_min=0.1,sigma_max=10.0,**kwargs):
    if max_feature_dim is None:
        max_feature_dim=max(feature_dim) if type(feature_dim) in [list,tuple] else feature_dim
    feature_dim=int(log_tuple(feature_dim))
    matrix=random_trafo(feature_dim)
    matrix=torch.tensor(matrix,dtype=torch.float32)
    X,Xa=func(feature_dim=feature_dim,max_feature_dim=feature_dim, **kwargs)
    Y=X @ matrix
    Ya=Xa @ matrix

    Y,Ya=zero_pad(Y, max_feature_dim, device=Y.device), zero_pad(Ya, max_feature_dim, device=Ya.device)

    return Y, Ya

def generate_batch(func,count, feature_dim, **kwargs):
    batch_X=[]
    batch_Xa=[]
    for _ in tqdm(range(count), desc="Transforming batch"):
        X, Xa=generate_dataset(func,feature_dim, **kwargs)
        batch_X.append(X)
        batch_Xa.append(Xa)
    return torch.stack(batch_X), torch.stack(batch_Xa)





if __name__=="__main__":
    from plt import *

    square=np.random.uniform((0.3,0.5),(0.7,0.9),(1000,2))
    mat=random_trafo(2)
    proj=square @ mat.T

    plt.figure(figsize=(10,6))
    plt.scatter(square[:,0],square[:,1],s=1,label='Original',alpha=0.5,color="midnightblue")
    plt.scatter(proj[:,0],proj[:,1],s=1,label='Projected',alpha=0.5,color="darkviolet")

    plt.show()




