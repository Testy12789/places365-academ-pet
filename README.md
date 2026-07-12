# Academ Pet Places

PyTorch project for scene classification from Places365-Standard using **EfficientNet-B2**, **CutMix**, and **MixUp**.  
Designed to demonstrate a clean, production-ready computer vision pipeline: centralized configuration, memory layout optimizations, dynamic data augmentations, stage-wise training, metric logging, and robust early stopping.

---

## Features
- **EfficientNet-B2:** Pretrained on ImageNet-1K with modified classifier for 365 output classes.
- **Dynamic Regularization:** Implements both **CutMix** and **MixUp** with a custom selector logic to avoid data noise.
- **Stage-wise Training:** Optimized fine-tuning split into isolated training stages (classifier-only first, followed by full-model tuning).
- **Mixed Precision:** Uses `torch.amp` (Autocast & GradScaler) alongside `torch.channels_last` for fast execution and lower VRAM usage.
- **Automated Checkpoints:** Stage-aware Early Stopping that tracks a customizable target metric (e.g., Precision, F1-Score) and manages `best.pth`/`last.pth` files.
- **Structured Metrics:** Dumps loss and comprehensive validation results (Accuracy, Weighted Recall, F1, Precision) directly into JSON history logs.

---

## Installation
```bash
git clone https://github.com/Testy12789/places365-academ-pet
cd academ-pet-places
pip install -r requirements.txt
```

---

## Configuration & Dataset
All hyperparameters, paths, and training rules are completely isolated inside `config.yaml`:
```yaml
BATCH: 24
LR: 1e-4
PATH_DS: "path/to/places365"
TARGET: "precision"
EPOCHS: 100
PATIENCE: 8
SAVE_WEIGHTS: true
```
> ⚠️ **Note on Weights:** Weights are not included in this repository (`models/` is inside `.gitignore`) due to local hardware storage limitations and high power consumption required to process 100+ GB of Places365 data on a laptop. You can easily reproduce training on a miniature subset of data for demo purposes.

---

## Usage

### Training
Execute the complete pipeline via:
```bash
python train.py
```
- Metrics will be saved sequentially to `logs/metrics_first_stage.json` and `logs/metrics_second_stage.json`.

### Inference Example
```python
from PIL import Image
# Load your image and run inference using your trained model instance
img = Image.open("path/to/your/image.jpg").convert("RGB")
```

### Plotting Metrics
```python
from plot import plot_train
plot_train("logs/metrics_first_stage.json")
```

---

## Important Architecture Notes
* **Augmentation Warning:** Never apply CutMix and MixUp to the same image simultaneously. Doing so destroys key visual features and generates pure noise (visual garbage) that completely breaks model convergence. The pipeline explicitly utilizes a random selector to prevent this.
* **Metric Computation:** Multi-class classification scores (Precision, Recall, F1) are safely pushed and computed on CPU to maintain `scikit-learn` stability.

---

## License
Apache 2 License

