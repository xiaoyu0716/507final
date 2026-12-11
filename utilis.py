import os
from pathlib import Path
import numpy as np
import pandas as pd
from model import MNISTClassifier
import torch

def load_data():
    ROOT_DIR = Path(__file__).resolve().parent
    df_path = ROOT_DIR / "data/mnist_label.csv"
    feature_path = ROOT_DIR / "data/dino_features.npy"
    image_path = ROOT_DIR / "data/mnist_image.npy"
    calculate = False
    try:
        df = pd.read_csv(df_path)
        dino_features = np.load(feature_path)
        sub_image = np.load(image_path)
        print("loaded cached features and labels")
        return df, dino_features, sub_image
    except Exception:
        print("data does not exixt")
        return None
    
def load_model(embed_dim = 128):
    ROOT_DIR = Path(__file__).resolve().parent
    model_path = ROOT_DIR / f"model/model{embed_dim}.pth"
    # print("model_path:", model_path, model_path.exists())
    model = MNISTClassifier(embedding_dim = embed_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(model_path, map_location = device))
    print("model loaded")

    model.eval()
    return model
   

def feature_extract(df, dino_features, images, model, ex_type = "pixel"):
    ## extract features return N*d metric
    if ex_type == "pixel":
        print(images.shape)
        images_flat = images.reshape(images.shape[0],-1)
        print(images_flat.shape)
        return images_flat
    if ex_type == "dino":
        print(dino_features.shape)
        return dino_features
    if ex_type == "mnist":
        image_tensor = torch.tensor(images)
        features = model.encode(image_tensor)
        print(features.shape)
        return features

def sample_subset(df, num_classes, sample_size, rng):
    # Randomly select classes
    classes = rng.choice(
        df["label"].unique(),
        size=num_classes,
        replace=False
    )

    # # Allocate samples approximately equally
    # base = total_samples // num_classes
    # remainder = total_samples % num_classes

    indices = []
    for i, label in enumerate(classes):
        candidates = df[df["label"] == label]["index"].to_numpy()
        selected = rng.choice(
            candidates,
            size=sample_size,
            replace=False
        )
        indices.extend(selected)
    return np.array(indices)

