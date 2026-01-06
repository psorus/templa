import torch
import numpy as np
from scipy.stats import chi2
from scipy.spatial.distance import mahalanobis
from tqdm import tqdm

def generate_ds():
    step=0#iterative
    max_num_cluster=5
    max_model_dim=100
    #max_model_dim=2
    every_n_dim=None#100#weird case: only works when None, else does not make any sense (quick_debug.py). However is set to 100 in config. By the readme, this gets overwritten when gen_one_train_one=True (which it is), but I don't see where.
    diversity=5#not used, I think...
    max_mean=5
    max_var=5
    inflate_full=True
    percentile=0.9
    
    if every_n_dim is None:
        dim=np.random.randint(low=2, high=max_model_dim+1)
        num_cluster=np.random.randint(low=2, high=max_num_cluster+1)
    else:
        dim=(step//max_num_cluster+1)*every_n_dim
        if dim==1:
            dim=max_model_dim
        num_cluster=step % max_num_cluster + 1
    
    max_mean=np.random.randint(low=2, high=max_mean+1)
    max_var=np.random.randint(low=2, high=max_var+1)
    weights=[1/num_cluster]*num_cluster
    
    sub_dims=None
    percentile=percentile
    delta=0.05
    inflate_scale=5.0
    
    means=[np.random.random(dim)*np.random.randint(1, max_mean, size=dim) for _ in range(num_cluster)]
    covariances=[]
    for _ in range(num_cluster): 
        diag = np.random.random(dim) * np.random.randint(low=1, high=max_var, size=dim)
        diag[diag == 0] = max_var / 2
        cov = np.diag(diag)
        covariances.append(cov)
    
    d=dim
    n=d if inflate_full else np.random.randint(1, d+1)
    
    sub_dims=np.sort(np.random.choice(d, size=n, replace=False)) if sub_dims is None else sub_dims
    
    threshold_plus_delta = chi2.ppf(percentile + delta, df=len(sub_dims))
    threshold_minus_delta = chi2.ppf(percentile - delta, df=len(sub_dims))
    
    inflated_covariances=[]
    inv_sub_covariances=[]
    
    for cov in covariances:
        cov_copy = cov.copy()  # do not affect the sampling of inliners
    
        sub_cov = cov_copy[sub_dims, :][:, sub_dims]  # the sub_cov defines a new (smaller) Gaussian
        # n x n ---> sub_dims x n ---> sub_dims x sub_dims
        inv_sub_covariances.append(np.linalg.inv(sub_cov))
    
        cov_copy[np.ix_(sub_dims, sub_dims)] *= inflate_scale
        inflated_covariances.append(cov_copy)
    
    def draw_samples(num_samples, covariances=covariances):
        samples=torch.zeros((num_samples, dim))
        component_choices=np.random.choice(len(weights), size=num_samples, p=weights)
        component_choices=torch.tensor(component_choices)
    
        for cluster_id in range(len(weights)):
            cluster_sample_mask=(component_choices==cluster_id)
            num_cluster_samples=cluster_sample_mask.sum().item()
            dist=torch.distributions.MultivariateNormal(
                loc=torch.tensor(means[cluster_id], dtype=torch.float32),
                covariance_matrix=torch.tensor(covariances[cluster_id], dtype=torch.float32)
            )
            samples[cluster_sample_mask]=dist.sample((num_cluster_samples,))
        return samples
    def draw_inflated_samples(num_samples):
        return draw_samples(num_samples, covariances=inflated_covariances)
    
    def mahalanobis_distance(sample, mean, inv_covariance):
        #probably not used
        return mahalanobis(sample, mean, inv_covariance)
    
    def batched_squared_mahalanobis_distance(X, mean, inv_cov):
        if not "torch" in str(type(X)):
            X = torch.tensor(X, dtype=torch.float32)
        if not "torch" in str(type(mean)):
            mean = torch.tensor(mean, dtype=torch.float32)
        if not "torch" in str(type(inv_cov)):
            inv_cov = torch.tensor(inv_cov, dtype=torch.float32)
        delta = X - mean
        delta = delta[:, sub_dims]
        delta = delta
    
        m_distances_squared = torch.diag(delta @ inv_cov @ delta.t())
        return m_distances_squared
    
    def draw_batched_data(num_inliners, num_local_anomalies):
        raw_inliners=draw_samples(int(num_inliners*1.5))
        raw_local_anomalies=draw_inflated_samples(int(num_local_anomalies*1.5))
    
        def get_squared_batched_dist(raw_samples):
            batch_dist = []
            for mean, inv_cov in zip(means, inv_sub_covariances):
                distances=batched_squared_mahalanobis_distance(raw_samples, mean, inv_cov)
                batch_dist.append(distances.unsqueeze(1))
            batch_dist=torch.cat(batch_dist, dim=1)
            return batch_dist
        
        inliners_squared_dist = get_squared_batched_dist(raw_inliners)
        local_anomalies_squared_dist = get_squared_batched_dist(raw_local_anomalies)
    
        min_inliners_squared_dist, _ = torch.min(inliners_squared_dist, dim=-1)
        min_local_anomalies_squared_dist, _ = torch.min(local_anomalies_squared_dist, dim=-1)
    
        inliners_mask=(min_inliners_squared_dist <= threshold_minus_delta)
        local_anomalies_mask=(min_local_anomalies_squared_dist >= threshold_plus_delta)
    
        inliners=raw_inliners[inliners_mask]
        local_anomalies=raw_local_anomalies[local_anomalies_mask]
    
        inliners=inliners[:num_inliners]
        local_anomalies=local_anomalies[:num_local_anomalies]
    
        def add_extra(existing_samples, target_num_samples, draw_func, allow_func):
            while existing_samples.shape[0] < target_num_samples:
                extra_samples = draw_func(target_num_samples - existing_samples.shape[0])
                extra_samples = extra_samples[allow_func(extra_samples)]
                if len(extra_samples) == 0:
                    continue
                existing_samples = torch.cat([existing_samples, extra_samples], dim=0)
            return existing_samples
    
        #print(inliners.shape, local_anomalies.shape)
    
        inliners=add_extra(inliners, num_inliners, lambda n: draw_samples(n), lambda data: torch.min(get_squared_batched_dist(data), dim=-1)[0] <= threshold_minus_delta)
        local_anomalies=add_extra(local_anomalies, num_local_anomalies, lambda n: draw_inflated_samples(n), lambda data: torch.min(get_squared_batched_dist(data), dim=-1)[0] >= threshold_plus_delta)
        return inliners, local_anomalies
    return draw_batched_data

def zero_pad(tensor, target_length):
    #makes sure tensor.shape[1]=target_length by padding with zeros
    current_length=tensor.shape[1]
    if current_length>=target_length:
        return tensor[:,:target_length]
    padding_length=target_length-current_length
    padding=torch.zeros((tensor.shape[0], padding_length), dtype=tensor.dtype)
    padded_tensor=torch.cat((tensor, padding), dim=1)
    return padded_tensor

def generate_batch(count, seql=5000):
    X, Xa=[], []
    for _ in tqdm(range(count)):
        draw_batched_data=generate_ds()
        normal, anomalies=draw_batched_data(seql, seql)
        normal=zero_pad(normal, 100)
        anomalies=zero_pad(anomalies, 100)
        X.append(normal)
        Xa.append(anomalies)
    X=torch.stack(X)
    Xa=torch.stack(Xa)
    return X, Xa



if True and __name__=="__main__":
    X,Xa=generate_batch(8000, seql=5000)


if False and __name__ == "__main__":
    from plt import plt
    from time import time

    t0=time()
    normal, anomalies=draw_batched_data(5000,5000)
    print(normal.shape, anomalies.shape)
    t1=time()
    print("Required time:", t1-t0)
    normal=normal.numpy()
    anomalies=anomalies.numpy()

    plt.scatter(normal[:,0], normal[:,1], c='blue', label='Normal', alpha=0.5)
    plt.scatter(anomalies[:,0], anomalies[:,1], c='red', label='Anomalies', alpha=0.5)

    plt.show()



