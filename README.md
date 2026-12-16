# CIFAKE AI Image Detection

This project trains two CNN classifiers that label an image as a real photograph (**REAL**) or an
AI-generated image (**FAKE**) on the [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
dataset. It then tests whether JPEG compression, blur or noise change their predictions, and compares the two models.

| Model | Author | Input | Initialization | What is trained |
|---|---|---|---|---|
| **ResNet-18** | Roger Carrillo | 32×32 upscaled to 224×224 | ImageNet-pretrained | final residual block (`layer4`) and new 2-class head |
| **Custom CNN** | Christian Vanegas | native 32×32 | random | all layers (3 conv blocks, ~0.29M parameters) |

Everything runs in a single notebook, `CIFAKE_AI_Image_Detector.ipynb`, from top to bottom. The committed copy includes the outputs of the full run reported below, so results, tables and figures can be read on GitHub without re-running it. It:

1. downloads CIFAKE;
2. removes exact duplicate images and any training image that also appears in the test set, then splits off 15% of the training data for validation;
3. trains ResNet-18, then the custom CNN, on the **same** split;
4. tests both models on the same test images in four conditions: clean, JPEG quality 30, Gaussian blur (radius 1 px) and Gaussian noise (σ = 0.05);
5. reports accuracy, F1 (FAKE as the positive class), ROC-AUC, confusion matrices, and correct and incorrect examples;
6. compares the models: metrics side by side, drop from clean images, ROC curves, learning curves, an exact McNemar test, and images both models get wrong.

## Quick start (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/), choose **File > Upload notebook** and select `CIFAKE_AI_Image_Detector.ipynb`.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**.

The first cell installs the dependencies and the notebook downloads the data itself; nothing else is needed.

## Run locally

### Requirements

- Python 3.10 or newer
- Internet access for installing packages and downloading CIFAKE and the pretrained weights
- About 2 GB of free disk space for the dataset, weights and outputs, plus space for packages
- A CUDA-capable NVIDIA GPU is recommended for the full run. CPU works but is much slower (see [Run time](#run-time)).

### 1. Get the code

```bash
git clone https://github.com/r0gercarrillo/CIFAKE-AI-Image-Image-Detection.git
cd CIFAKE-AI-Image-Image-Detection
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.\.venv\Scripts\python.exe` directly.

### 3. Install dependencies

**With an NVIDIA GPU**, install the CUDA build of PyTorch first; the default `pip install torch` on Windows is CPU-only. Pick the command for your system at [pytorch.org/get-started](https://pytorch.org/get-started/locally/), for example:

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Then install the rest (on CPU-only machines this also installs PyTorch):

```bash
python -m pip install -r requirements.txt
```

Check that the GPU is visible (prints `True` on a working CUDA setup):

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 4. Get the data

No manual download is needed. The notebook calls
`kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")`, which downloads
the public dataset (about 100 MB) into `outputs/cache/kaggle/` on the first run and reuses it after that.
No Kaggle account is required for this public dataset; if KaggleHub asks for credentials, follow
[KaggleHub's authentication instructions](https://github.com/Kaggle/kagglehub#authenticate).

The dataset contains 60,000 REAL and 60,000 FAKE 32×32 images: 100,000 for training and 20,000 for testing,
in `train/REAL`, `train/FAKE`, `test/REAL` and `test/FAKE` folders.

### 5. Train and evaluate

```bash
jupyter notebook CIFAKE_AI_Image_Detector.ipynb
```

Then choose **Run > Run All Cells** (in VS Code: **Run All**). Training and evaluation of both models
happen in that single run; there are no separate scripts.

To run it without opening Jupyter (results are written into the executed copy and `outputs/`):

```bash
jupyter nbconvert --to notebook --execute CIFAKE_AI_Image_Detector.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=-1
```

### 6. Choose a run size

Set `QUICK_TEST` in the settings cell (the second code cell) before running:

- `QUICK_TEST = True`: two epochs on up to 2,000 training images, with 400 validation and 400 test images. It checks that everything installs and runs. **These are not the reported results.**
- `QUICK_TEST = False` (the default): ten epochs on all training, validation and test images. **Use this setting to reproduce the reported results.**

After changing `QUICK_TEST`, restart the kernel and run all cells from the top: the setting controls the output folder, the data subsets and the number of epochs.

## Settings and reproducibility

| Setting | Value |
|---|---|
| Random seed | 42 (Python, NumPy, PyTorch; reseeded before the custom CNN) |
| Split | 85% train / 15% validation of the training images; the official 20,000-image test set |
| Batch size / epochs | 32 / 10 for both models |
| Checkpoint selection | lowest validation loss |
| Decision threshold | P(FAKE) ≥ 0.5 |
| ResNet-18 optimizer | AdamW, learning rate 1e-4 (`layer4`) and 1e-3 (head), weight decay 1e-4 |
| Custom CNN optimizer | AdamW, learning rate 1e-3 with cosine decay, weight decay 1e-4 |
| Augmentation | random horizontal flip (both models) |
| Test modifications | applied at native 32×32 before each model's preprocessing; the noise for each image is seeded from its content, so both models see identical noisy images |

cuDNN is set to deterministic mode. Results on a different GPU model, driver or PyTorch version can
still differ in the last decimal places.

## Outputs

Each run writes to `outputs/full_run/` (or `outputs/quick_test/`):

| File | Contents |
|---|---|
| `resnet18_best.pt`, `custom_cnn_best.pt` | best checkpoint of each model |
| `resnet_history.csv`, `custom_cnn_history.csv` | loss and accuracy per epoch |
| `resnet_results.csv`, `custom_cnn_results.csv` | accuracy, F1 and ROC-AUC per test condition |
| `model_comparison_results.csv` | both models' metrics in one table |
| `model_summary.csv` | parameter counts, best epoch, training time |
| `robustness_change_from_clean.csv` | change of each metric from clean images |
| `mcnemar_tests.csv` | paired comparison and McNemar p-value per condition |
| `figures/*.png` | confusion matrices, examples, and comparison charts |

`outputs/` is excluded from Git.

## Run time

Measured on an NVIDIA GeForce RTX 2070 (8 GB), PyTorch 2.14.1 with CUDA 13.0:

| Run | Total time | Breakdown |
|---|---|---|
| `QUICK_TEST = True` | 3.4 min | includes the first dataset download |
| `QUICK_TEST = False` | 70.6 min | ResNet-18 training 49.9 min, custom CNN training 15.4 min; the rest is the duplicate check and testing both models on 4 × 20,000 images |

A Colab T4 GPU should take a similar time. On a CPU the full run takes many hours, mostly for ResNet-18 at 224×224.

## Results

Full run (`QUICK_TEST = False`) on the 20,000-image test set. FAKE is the positive class; threshold P(FAKE) ≥ 0.5.

| Condition | ResNet-18 accuracy | ResNet-18 F1 | ResNet-18 ROC-AUC | Custom CNN accuracy | Custom CNN F1 | Custom CNN ROC-AUC | McNemar p |
|---|---|---|---|---|---|---|---|
| clean | **0.9751** | **0.9752** | **0.9971** | 0.9679 | 0.9679 | 0.9954 | 8.6e-08 |
| JPEG (quality 30) | **0.9294** | **0.9256** | **0.9879** | 0.8853 | 0.8725 | 0.9797 | 1.5e-90 |
| blur (radius 1) | 0.6289 | **0.4931** | 0.7458 | 0.6285 | 0.4411 | **0.7734** | 0.92 |
| noise (σ = 0.05) | 0.7225 | 0.6176 | 0.9624 | **0.9228** | **0.9201** | **0.9814** | < 1e-300 |

| Model | Total parameters | Trainable parameters | Best epoch | Training time |
|---|---|---|---|---|
| ResNet-18 | 11,177,538 | 8,394,754 | 7 | 49.9 min |
| Custom CNN | 287,714 | 287,714 | 10 | 15.4 min |

- Clean training: 84,708 images; validation: 14,914; test: 20,000. 378 training images identical to test images were removed.
- ResNet-18 is slightly better on clean and JPEG images; the custom CNN, with 39× fewer parameters, is far more robust to noise.
- Every modification mostly turns FAKE predictions into REAL ones. Under noise, ResNet-18 keeps a high ROC-AUC (0.962) but calls 55% of fakes REAL: its scores still rank images well, but they fall below the 0.5 threshold.
- Blur hurts both models about equally (McNemar p = 0.92).

Confusion matrices, examples and comparison charts are in `outputs/full_run/figures/` after a run.

## Contributions

- **Roger Carrillo:** data download, duplicate checking and train/validation/test split; ResNet-18 fine-tuning; test-time modifications (JPEG, blur, noise); evaluation metrics, confusion matrices and example predictions for ResNet-18.
- **Christian Vanegas:** custom CNN (design, training and evaluation); shared training and evaluation functions used by both models; model comparison (metrics tables, robustness changes, ROC and learning curves, McNemar test, shared errors); README, `requirements.txt` and reproducibility setup.

## References

- Dataset: J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images," *IEEE Access*, vol. 12, 2024. [DOI](https://doi.org/10.1109/ACCESS.2024.3356122), [arXiv](https://arxiv.org/abs/2303.14126), [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).
- Real images: A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," 2009 ([CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)).
- ResNet: K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016. Pretrained weights from [torchvision](https://docs.pytorch.org/vision/stable/models/resnet.html).
- Libraries: [PyTorch](https://pytorch.org/), [KaggleHub](https://github.com/Kaggle/kagglehub), [scikit-learn](https://scikit-learn.org/), [SciPy](https://scipy.org/), [Pillow](https://pillow.readthedocs.io/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [Matplotlib](https://matplotlib.org/), [tqdm](https://github.com/tqdm/tqdm).
