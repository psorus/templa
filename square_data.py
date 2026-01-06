import torch
import torch.distributions as distributions
from tqdm import tqdm
import numpy as np


def log_uniform(lower, upper):
    return torch.exp(torch.rand(1) * (torch.log(torch.tensor(upper)) - torch.log(torch.tensor(lower))) + torch.log(torch.tensor(lower))).item()


def generate_random_cmm(max_components, feature_dim, device=None, max_mean=5.0, min_deviation=0.25,max_deviation=2.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    num_components = torch.randint(1, max_components + 1, (1,)).item()
    alpha = torch.ones(num_components) * 1.0 # Symmetric prior
    mixing_probs = distributions.Dirichlet(alpha).sample()
    min_val, max_val = -max_mean, max_mean
    means = (max_val - min_val) * torch.rand(num_components, feature_dim) + min_val
    deviations = (max_deviation - min_deviation) * torch.rand(num_components, feature_dim) + min_deviation


    return {"num_components": num_components,
            "mixing_probs": mixing_probs.to(device),
            "means": means.to(device),
            "deviations": deviations.to(device)}

def inflate(num_components, mixing_probs, means, deviations, factor=2):
    deviations2=deviations*factor
    return {"num_components": num_components,
            "mixing_probs": mixing_probs,
            "means": means,
            "deviations": deviations2}


def generate_cmm_samples(num_samples, num_components, mixing_probs, means, deviations, device=None):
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

            center=means[k]
            dev=deviations[k]
            minimum, maximum=center-dev, center+dev

            samples[component_mask] = torch.rand(num_k_samples, feature_dim, device=device)*(maximum - minimum)+minimum
            
    return samples, indices

def cubic_distance(samples, mean, deviation):
    diff = torch.abs(samples - mean)
    scaled_diff = diff / (deviation+1e-6)
    cubic_dist = torch.max(scaled_diff, dim=1)[0]
    return cubic_dist


def check_normal(samples, num_components, mixing_probs, means, deviations,border=None, extend=0.05, flip_extend=False, device=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    feature_dim=len(means[0])
    probs = torch.zeros(samples.shape[0], num_components, device=device)
    for k in range(num_components):
        probs[:, k] = cubic_distance(samples, means[k], deviations[k])
    probs=torch.min(probs, dim=1)[0]
    if flip_extend:
        extend=-extend
    index=probs<=(1-extend)
    #print("checking for normal", (1-extend), index.float().mean())
    #print(probs.min(), probs.max())
    return index, border

def assert_length(func):
    def wrapper(N, *args, border=None, increase=1.5, **kwargs):
        data, border=func(int(N*increase), *args,**kwargs, border=border)
        #print("got",len(data))
        while len(data)<N:
            togen=int(N*increase)-len(data)
            more_data, _ =func(togen, *args,**kwargs, border=border)
            increase+=0.5
            #print("got",len(more_data))
            if len(more_data)==0:
                continue
            data=torch.cat([data, more_data], dim=0)
        return data[:N], border
    return wrapper

@assert_length
def generate_normal(N, model, delta,device=None, border=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    #print("CALLED NORMAL",N)
    X, Z = generate_cmm_samples(N,**model, device=device)
    normal_index, border= check_normal(X,**model, extend=delta, flip_extend=False, border=border, device=device)
    X, Z= X[normal_index], Z[normal_index]
    return X, border
@assert_length
def generate_abnormal(N, model, delta, anomaly_inflation,device=None, border=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    #print("CALLED ABNORMAL",N)
    X, Z = generate_cmm_samples(N,**inflate(**model, factor=anomaly_inflation), device=device)
    abnormal_index=~check_normal(X,border=border, extend=delta, flip_extend=True, **model, device=device)[0] 
    X, Z= X[abnormal_index], Z[abnormal_index]
    return X, border





# --- Example Usage ---
max_components = 10   # Number of components
D = 2   # Feature dimension (for easy plotting)
N = 5000 # Number of samples
delta=0.05
max_mean=5.0
min_deviation=0.25
max_deviation=2.0
anomaly_inflation=5.0
samples_per_batch=8
batch_count=1000

def generate_dataset(samples,feature_dim,device=None, max_components=max_components, max_mean=max_mean, delta=delta, min_deviation=min_deviation,max_deviation=max_deviation, anomaly_inflation=anomaly_inflation):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if not device else device
    mixture=generate_random_cmm(max_components, feature_dim, device=device, max_mean=max_mean, min_deviation=min_deviation, max_deviation=max_deviation)
    X, border=generate_normal(samples, inflate(**mixture, factor=(1-delta)), 0, device=device)#speed up by extracting the delta calculation to solve COD problems.
    Xa, _=generate_abnormal(samples, mixture, delta, anomaly_inflation, border=border, device=device)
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
    
    X, Xa=generate_dataset(N,D, device="cpu")
    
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




