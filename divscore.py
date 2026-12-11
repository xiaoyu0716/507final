from sklearn.metrics.pairwise import cosine_similarity
from vendi_score import vendi
from utilis import load_data, load_model, feature_extract, sample_subset
import torch
import pandas as pd
import numpy as np
from pathlib import Path

def vendi_cal(features):
    K = cosine_similarity(features)
    score = vendi.score_K(K)
    return score

## iteration calculation and results save

def vendi_sweep(df, dino_features, sub_image):
    num_classes = range(1,11)
    num_trials = range(20)
    model_dim = [4, 8, 16, 32, 64, 128]
    sample_size = [3, 5, 8, 10, 13]
    features_dict = construct_feature_dict(df, dino_features, sub_image)
    results = []
    rng = np.random.default_rng(42)
    for n_class in num_classes:
        for size in sample_size:
            for trial in num_trials:
                indices = sample_subset(df, n_class, size, rng)

                for (method, dim), features in features_dict.items():
                    score = vendi_cal(features[indices])

                    results.append({
                        "num_classes": n_class,
                        "samples_each": size,
                        "trial": trial,
                        "repre_method": method,
                        "dim": dim,
                        "vendi_score": score
                    })
                    print(
                        f"num_classes: {n_class},"
                        f"samples_each: {size},"
                        f"trial: {trial},"
                        f"repre_method: {method},"
                        f"dim: {dim},"
                        f"vendi_score: {score}"
                    )
    result_df = pd.DataFrame(results)
    ROOT_DIR = Path(__file__).resolve().parent
    save_path = ROOT_DIR / "result/vendi_score.csv"
    result_df.to_csv(save_path, index = False)
    print("result saved")
                            

def construct_feature_dict(df, dino_features, sub_image):
    features_dict = {}
    model_dim = [4, 8, 16, 32, 64, 128]
    for method in ["pixel", "dino"]:
        features = feature_extract(df, dino_features, sub_image, None, method)
        if isinstance(features, torch.Tensor):
            features = features.detach().cpu().numpy()
        features_dict[(method, None)] = features
    ## MNIST encoding for different dim
    method = "mnist"
    for dim in model_dim:
        model = load_model(dim)
        model.eval()
        with torch.no_grad():
            features = feature_extract(df, dino_features, sub_image, model, method)
        if isinstance(features, torch.Tensor):
            features = features.detach().cpu().numpy()
        features_dict[(method, dim)] = features
    print(f"length of feature dict{len(features_dict)}")
    return features_dict