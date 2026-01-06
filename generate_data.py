import torch
import torch.distributions as distributions
from tqdm import tqdm
import numpy as np


def log_uniform(lower, upper):
    return torch.exp(torch.rand(1) * (torch.log(torch.tensor(upper)) - torch.log(torch.tensor(lower))) + torch.log(torch.tensor(lower))).item()

def lin_uniform(lower, upper):
    return torch.rand(1) * (upper - lower) + lower

def log_tuple(tpl):
    if isinstance(tpl, tuple) or isinstance(tpl, list):
        return log_uniform(tpl[0], tpl[1])#.numpy()
    else:
        return tpl
def lin_tuple(tpl):
    if isinstance(tpl, tuple) or isinstance(tpl, list):
        return lin_uniform(tpl[0], tpl[1])#.numpy()
    else:
        return tpl

def random_covariance(feature_dim, variance_scale, variance_uniformity):
    #variance_scale=log_tuple(variance_scale)
    #variance_uniformity=log_tuple(variance_uniformity)
    L_matrix = torch.randn(feature_dim, feature_dim) * variance_scale
    L = torch.tril(L_matrix)
    L.diagonal().abs_().add_(1e-5+variance_uniformity*variance_scale)
    cov = L @ L.T
    cov = 0.5* (cov + cov.T)  # Ensure symmetry
    eigenv=torch.linalg.eigvalsh(cov)
    #print(cov)
    #print(eigenv)
    #print(eigenv.min())
    toadd=eigenv.min()
    count=100
    while count>0 and (toadd:=torch.linalg.eigvalsh(cov).min())<1e-5:
        #print("loooop", torch.linalg.eigvalsh(cov).min())
        cov = cov - 10*(toadd-1e-5)*torch.eye(feature_dim)
        count-=1
    if count<=0:
        return random_covariance(feature_dim, variance_scale, variance_uniformity)
    jitter = 1e-2 * torch.eye(feature_dim)
    cov += jitter  # Add jitter for numerical stability
    return cov

def random_covariance(feature_dim, variance_scale, variance_uniformity):
    #their version, uniformity ignored
    diag=torch.rand(feature_dim)*variance_scale
    diag=torch.clamp(diag, min=1e-2)
    cov=torch.diag(diag)
    eigenv=torch.linalg.eigvalsh(cov)
    #print(cov)
    #print(eigenv)
    #print(eigenv.min())
    toadd=eigenv.min()
    count=100
    while count>0 and (toadd:=torch.linalg.eigvalsh(cov).min())<1e-5:
        #print("loooop", torch.linalg.eigvalsh(cov).min())
        cov = cov - 10*(toadd-1e-5)*torch.eye(feature_dim)
        count-=1
    if count<=0:
        return random_covariance(feature_dim, variance_scale, variance_uniformity)
    return cov


def generate_random_gmm(max_components, feature_dim, device=None, max_mean=5.0, min_variance_scale=0.25,max_variance_scale=2.0, min_variance_uniformity=0.1,max_variance_uniformity=1.0):
    max_mean=lin_tuple(max_mean)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    variance_scale=log_uniform(min_variance_scale, max_variance_scale)
    variance_uniformity=log_uniform(min_variance_uniformity, max_variance_uniformity)
    #print(feature_dim, max_mean, variance_scale, variance_uniformity)
    num_components = torch.randint(1, max_components + 1, (1,)).item()
    alpha = torch.ones(num_components) * 1.0 # Symmetric prior
    mixing_probs = distributions.Dirichlet(alpha).sample()
    min_val, max_val = -max_mean, max_mean
    means = (max_val - min_val) * torch.rand(num_components, feature_dim) + min_val
    covariances = []
    for _ in range(num_components):
        cov=random_covariance(feature_dim, variance_scale, variance_uniformity)
        covariances.append(cov.unsqueeze(0))
    covariances = torch.cat(covariances, dim=0)

    #print("generated gmm")
    return {"num_components": num_components,
            "mixing_probs": mixing_probs.to(device),
            "means": means.to(device),
            "covariances": covariances.to(device)}

def inflate(num_components, mixing_probs, means, covariances, factor=2):
    covariances2=covariances*factor
    return {"num_components": num_components,
            "mixing_probs": mixing_probs,
            "means": means,
            "covariances": covariances2}


def generate_gmm_samples(num_samples, num_components, mixing_probs, means, covariances, device=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    feature_dim=len(means[0])

    # --- 2. GMM Sampling Process ---

    # Step A: Choose a component index (z) for each sample.
    # The categorical distribution uses the mixing_probs (pi_k).
    categorical = distributions.Categorical(mixing_probs)
    # The 'indices' tensor tells us which Gaussian to sample from for each point.
    indices = categorical.sample((num_samples,))

    # Step B: Sample data (x) from the chosen Gaussian component.
    samples = torch.zeros(num_samples, feature_dim, device=device)

    # Loop through each component and sample the required number of points
    for k in range(num_components):
        # Find all samples assigned to component k
        component_mask = (indices == k)
        num_k_samples = component_mask.sum()

        if num_k_samples > 0:
            # Create the Multivariate Normal distribution for this component
            # Use torch.distributions.MultivariateNormal
            # For efficiency, we use a Cholesky-based covariance (L @ L.T)
            # The ._unbroadcasted_scale_tril is derived from the Cholesky factor L
            # from the random initialization (L is the lower triangular factor).
            
            # The standard PyTorch way:
            mvn = distributions.MultivariateNormal(
                loc=means[k], 
                covariance_matrix=covariances[k],
            )
            
            # Generate the samples for this component
            samples[component_mask] = mvn.sample((num_k_samples,))

    return samples, indices

def check_normal(samples, num_components, mixing_probs, means, covariances,border=None, extend=0.05, flip_extend=False, device=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    feature_dim=len(means[0])
    mvns = [distributions.MultivariateNormal(loc=means[k], covariance_matrix=covariances[k]) for k in range(num_components)]
    probs = torch.zeros(samples.shape[0], num_components, device=device)
    for k in range(num_components):
        probs[:, k] = mvns[k].log_prob(samples)
    if feature_dim<25 and False:#exact calculation inefficient in high dimensions because of numerical instability
        probs=torch.sum(torch.exp(probs)*mixing_probs, dim=1)
    else:
        probs=torch.max(probs+torch.log(mixing_probs), dim=1)[0]
    #probs=torch.sum(torch.exp(probs), dim=1)
    if border is None:
        #take 1 percentile as border
        border=probs.kthvalue(int(0.01*len(probs)))[0]
    if flip_extend:
        extend=-extend
    #print(probs.min(), probs.mean(), probs.max(), border)
    index=probs>=border*(1+extend)
    return index, border

def assert_length(func):
    def wrapper(N, *args, border=None, increase=1.5, **kwargs):
        data, border=func(int(N*increase), *args,**kwargs, border=border)
        #print("got",len(data))
        while len(data)<N:
            togen=int(N*increase)-len(data)
            more_data, _ =func(togen, *args,**kwargs, border=border)#, show=increase>=10.0)
            increase+=0.5
            #print("got",len(more_data))
            if len(more_data)==0:
                continue
            data=torch.cat([data, more_data], dim=0)
        return data[:N], border
    return wrapper

@assert_length
def generate_normal(N, model, delta,device=None, border=None, show=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    if show or False: print("CALLED NORMAL",N)
    X, Z = generate_gmm_samples(N,**model, device=device)
    normal_index, border= check_normal(X,**model, extend=delta, flip_extend=False, border=border, device=device)
    X, Z= X[normal_index], Z[normal_index]
    return X, border
@assert_length
def generate_abnormal(N, model, delta, anomaly_inflation,device=None, border=None, show=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    if show or False: print("CALLED ABNORMAL",N)
    X, Z = generate_gmm_samples(N,**inflate(**model, factor=anomaly_inflation), device=device)
    abnormal_index=~check_normal(X,border=border, extend=delta, flip_extend=True, **model, device=device)[0] 
    X, Z= X[abnormal_index], Z[abnormal_index]
    return X, border





# --- Example Usage ---
max_components = 10   # Number of components
D = 100   # Feature dimension (for easy plotting)
N = 5000 # Number of samples
delta=0.1
max_mean=5.0
min_variance_scale=0.25
max_variance_scale=2.0
min_variance_uniformity=0.1
max_variance_uniformity=1.0
anomaly_inflation=5.0
samples_per_batch=8
batch_count=1000

def zero_pad(X, target_dim, device=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    current_dim=X.shape[1]
    if current_dim>=target_dim:
        return X
    padding=torch.zeros(X.shape[0], target_dim-current_dim, device=device)
    return torch.cat([X, padding], dim=1)

def generate_dataset(samples,feature_dim,device=None,max_feature_dim=None,max_components=max_components, max_mean=max_mean, delta=delta, min_variance_scale=min_variance_scale, max_variance_scale=max_variance_scale, min_variance_uniformity=min_variance_uniformity, max_variance_uniformity=max_variance_uniformity, anomaly_inflation=anomaly_inflation):
    if max_feature_dim is None:
        max_feature_dim=max(feature_dim) if isinstance(feature_dim, (list, tuple)) else feature_dim
    feature_dim=int(log_tuple(feature_dim))
    if feature_dim>max_feature_dim:
        feature_dim=max_feature_dim

    delta=lin_tuple(delta)
    max_mean=lin_tuple(max_mean)
    max_variance_scale=lin_tuple(max_variance_scale)
    max_variance_uniformity=lin_tuple(max_variance_uniformity)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    mixture=generate_random_gmm(max_components, feature_dim, device=device, max_mean=max_mean, min_variance_scale=min_variance_scale, max_variance_scale=max_variance_scale, min_variance_uniformity=min_variance_uniformity, max_variance_uniformity=max_variance_uniformity)
    X, border=generate_normal(samples, mixture, delta, device=device)
    Xa, _=generate_abnormal(samples, mixture, delta, anomaly_inflation, border=border, device=device)
    X, Xa=zero_pad(X, max_feature_dim, device=device), zero_pad(Xa, max_feature_dim, device=device)
    return X, Xa

def generate_batch(count, samples, feature_dim, device=None, **kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    batch_X=[]
    batch_Xa=[]
    for _ in tqdm(range(count), desc="Generating batch"):
        X, Xa=generate_dataset(samples, feature_dim, device=device, **kwargs)
        batch_X.append(X)
        batch_Xa.append(Xa)
    return torch.stack(batch_X), torch.stack(batch_Xa)
    

if False and __name__=="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normals, abnormals=generate_batch(batch_count*samples_per_batch, N, D, device=device)
    np.savez_compressed("one_batch.npz",normals=normals.cpu().numpy(), abnormals=abnormals.cpu().numpy())

if True and __name__=="__main__":
    
    from time import time
    t0=time()
    
    X, Xa=generate_dataset(N,[10,D])

    print(X.shape, Xa.shape)
    exit()
    
    t1=time()
    print("Required time", t1-t0)
    #import numpy as np
    #print(np.unique(Z.numpy(), return_counts=True))
    
    print(f"Generated samples (X) shape: {X.shape}")
    # print("\nFirst 5 samples:\n", X[:5])
    
    from plt import plt
    plt.figure(figsize=(7, 7))
    # Scatter plot, color-coded by the component index (Z)
    plt.scatter(X[:, 0].numpy(), X[:, 1].numpy(), c="green", s=20)
    plt.scatter(Xa[:, 0].numpy(), Xa[:, 1].numpy(), c="red", s=20)
    plt.title(f'Samples from a Random-Component GMM (D={D})')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show()




