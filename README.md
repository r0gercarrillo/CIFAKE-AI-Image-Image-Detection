# CIFAKE AI Image Detection

This repository contains a Jupyter notebook that trains and evaluates a ResNet-18 classifier & [INSERT SECOND MODEL] for the CIFAKE REAL/FAKE image task. The notebook downloads the dataset, checks exact duplicate images before creating the validation split, trains the model, and evaluates it on clean and modified test images.

## Run locally or on Google Colab with just using the .ipynb file

### Requirements

- Python 3.10 or newer
- Internet access for installing packages and downloading CIFAKE and pretrained weights
- Enough disk space for the dataset, package caches, and model outputs
- A CUDA-capable GPU is recommended for the full training run. CPU execution is supported but may take substantially longer.

### 1. Get the code

Clone the repository, or download it from GitHub and open a terminal in the project directory:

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

If PowerShell blocks environment activation, use the Python executable inside `.venv` directly or follow your local Python installation's guidance for enabling scripts.

### 3. Install dependencies

Update pip and install Jupyter plus the packages used by the notebook:

```bash
python -m pip install --upgrade pip
python -m pip install jupyter torch torchvision kagglehub numpy pandas scikit-learn matplotlib pillow tqdm
```

### 4. Download data and run the notebook

Start Jupyter from the repository directory:

```bash
jupyter notebook CIFAKE_AI_Image_Detector.ipynb
```

In the notebook, run the setup cell and then run the remaining cells from top to bottom. KaggleHub downloads the CIFAKE dataset automatically on its first use; subsequent runs can reuse the local cache. The notebook expects the downloaded data to contain `train/REAL`, `train/FAKE`, `test/REAL`, and `test/FAKE` folders.

### 5. Choose a run size

In the configuration cell, set `QUICK_TEST` before running the notebook:

- `QUICK_TEST = True` runs two epochs using up to 2,000 training images and 400 each for validation and test. Use this to check that local dependencies, data download, and notebook execution work. These subset results are not the final full-dataset results.
- `QUICK_TEST = False` runs ten epochs using all eligible training, validation, and test images. Use this setting for reported results.

The notebook fixes the random seed at 42, uses batch size 32, and selects the device automatically. It uses CUDA if available; otherwise it falls back to CPU. The full run may take much longer on CPU.

For a fresh run, restart the kernel and run all cells from the top after changing `QUICK_TEST`. The setting controls output directories, subsets, and epoch count, so changing it midway through a run is not recommended.
