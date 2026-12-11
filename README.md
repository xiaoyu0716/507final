# MNIST Representation Diversity Analysis

This project compares the diversity of MNIST subsets under three feature representations:

- raw image pixels;
- DINOv2 embeddings; and
- embeddings from trained MNIST CNN classifiers with latent dimensions 4, 8, 16, 32, 64, and 128.

Diversity is measured with the Vendi Score using a cosine-similarity kernel.

## Workflow

The project has two stages.

### 1. GPU data preparation and model training

`507proj.ipynb` was run in Google Colab with a GPU. It:

1. downloads MNIST from Hugging Face (`ylecun/mnist`);
2. selects the first 200 training images and their labels;
3. uses `facebook/dinov2-small` to extract DINOv2 features in batches;
4. saves the images, labels, and DINOv2 features; and
5. trains MNIST CNN classifiers with different embedding dimensions and saves their weights.

The generated files were then placed in this repository as follows:

```text
data/
  mnist_image.npy       # 200 MNIST images
  mnist_label.csv       # image indices and class labels
  dino_features.npy     # DINOv2 feature vectors for the same images

model/
  model4.pth
  model8.pth
  model16.pth
  model32.pth
  model64.pth
  model128.pth
```

The notebook uses hard-coded Google Drive paths under `/content/drive/MyDrive/`. To regenerate the files, run the notebook in order in Google Colab, update those paths if necessary, and copy the three generated data files and six model checkpoints into the directories shown above. For each checkpoint, set the classifier's `embedding_dim` and output filename to the same value.

### 2. Local diversity analysis

The remaining Python files load and analyze the prepared data:

- `model.py` defines the MNIST CNN and its embedding layer.
- `utilis.py` loads data and checkpoints, extracts each representation, and samples balanced subsets.
- `divscore.py` computes cosine-similarity Vendi Scores over the experiment grid.
- `pipeline.py` runs the full experiment.
- `score_ana.py` aggregates the experiment output and creates tables and figures.

The full experiment evaluates:

- 1 through 10 selected classes;
- 3, 5, 8, 10, or 13 samples per selected class;
- 20 random trials per setting; and
- raw pixels, DINOv2, and all six MNIST CNN embedding dimensions.

Sampling is reproducible with NumPy seed 42.

## Setup

Use Python 3.10 or later. From `proj_code/`, install the required packages:

```bash
python3 -m pip install numpy pandas matplotlib scikit-learn torch torchvision vendi-score
```

Regenerating the GPU-derived data also requires Jupyter/Google Colab plus:

```bash
python3 -m pip install datasets transformers
```

## Run the experiment

Run all commands from this directory:

```bash
cd proj_code
python3 pipeline.py
```

This loads the files in `data/` and `model/`, performs the Vendi Score sweep, and writes:

```text
result/vendi_score.csv
```

Each row contains the number of selected classes, samples per class, trial number, representation method, embedding dimension (for MNIST CNN features), and Vendi Score.

## Generate summaries and plots

After `result/vendi_score.csv` exists, run:

```bash
python3 score_ana.py
```

This analysis is intended to produce:

```text
result/summary1_vendi_score.csv  # grouped means and standard deviations
result/summary_vendi_score.csv   # adds readable representation names and mean ± SD
result/summary_size10.csv        # results using 10 samples per class
result/class_10_summary.csv      # results using all 10 classes
result/vendi_num_classes.pdf     # score versus number of classes
result/vendi_num_classes.png     # score versus number of classes
result/vendi_num_samples.png     # score versus samples per class
```

Note: the current `score_ana.py` contains trailing `/` characters in several CSV file paths. Remove those trailing slashes before running the script (for example, use `result/vendi_score.csv` rather than `result/vendi_score.csv/`).

## Reproduce everything from scratch

1. Open `507proj.ipynb` in Google Colab and enable a GPU runtime.
2. Run the notebook to download MNIST, extract DINOv2 features, and train the six CNN embedding variants.
3. Copy the generated arrays/CSV into `data/` and checkpoints into `model/`.
4. Run `python3 pipeline.py` to create `result/vendi_score.csv`.
5. Correct the trailing slashes described above and run `python3 score_ana.py` to generate the summary tables and plots.
