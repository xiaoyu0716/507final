import os
from pathlib import Path
import numpy as np
import pandas as pd
from model import MNISTClassifier
import torch
from divscore import vendi_cal, vendi_sweep
from utilis import load_data, load_model, feature_extract, sample_subset
## select the subset given the number of classes and sample size for each method



    
def main():
    # script_dir = Path(__file__).resolve().parent
    # print(script_dir)
    rng = np.random.default_rng(42)
    df, dino_features, sub_image = load_data()
    # model = load_model(16)
    repre_method = ["pixel", "dino", "mnist"]
    vendi_sweep(df, dino_features, sub_image)
    # features = feature_extract(df, dino_features, sub_image, model, ex_type = "mnist").detach().numpy()
    # indices = sample_subset(
    #     df,
    #     num_classes=3,
    #     sample_size=10,
    #     rng=rng
    # )
    # vendi_score = vendi_cal(features[indices])
    # print(vendi_score)
    # print(df.groupby("label").count().min())
    # print(indices)
    # print(df.iloc[indices]["label"].value_counts())


if __name__ == "__main__":
    main()