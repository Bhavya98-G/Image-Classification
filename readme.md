# 🍎 Fruit Ripeness Image Classifier (PyTorch)

This project implements an **image classification system** to identify the **ripeness stage of fruits** (e.g., unripe, ripe, rotten) using **PyTorch** and a **ResNet-18** deep learning model.
The model is trained on a labeled fruit ripeness image dataset and achieves good generalization through transfer learning.

---

## 📌 Project Overview

* **Task**: Multi-class image classification
* **Domain**: Computer Vision
* **Framework**: PyTorch
* **Model**: ResNet-18 (Transfer Learning)
* **Dataset**: Fruit Ripeness Dataset (Kaggle)

The notebook covers the **complete ML pipeline**:

* Data loading & preprocessing
* Dataset normalization
* Model training & evaluation
* Model checkpointing & saving

---

## 🧠 Model Architecture

* **Base Model**: `ResNet18`
* **Pretrained**: Yes
* **Final Layer**: Fully Connected layer replaced for custom number of classes

```python
resnet18_model = models.resnet18()
num_ftrs = resnet18_model.fc.in_features
resnet18_model.fc = nn.Linear(num_ftrs, number_of_classes)
```

---

## 📂 Dataset Structure

The dataset is loaded using `torchvision.datasets.ImageFolder`, which expects the following structure:

```
dataset/
│── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
│── test/
│   ├── class_1/
│   ├── class_2/
│   └── ...
```

Each folder name corresponds to a **fruit ripeness category**.

---

## 🔄 Data Preprocessing

* Resize images to **224 × 224**
* Convert images to tensors
* Compute dataset **mean & standard deviation**
* Normalize images using computed statistics

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
```

---

## 🚀 Training Pipeline

* **Loss Function**: Cross-Entropy Loss
* **Optimizer**: Adam / SGD (as defined in notebook)
* **Batch Size**: 32
* **Device Support**: CPU / GPU (CUDA)

Training loop includes:

* Forward pass
* Backpropagation
* Accuracy tracking
* Validation after each epoch
* Best model checkpoint saving

---

## 💾 Model Saving & Checkpointing

* Best model saved as:

  ```
  model_best_checkpoint.pth.tar
  ```
* Final trained model exported as:

  ```
  best_model.pth
  ```

```python
torch.save(resnet18_model, 'best_model.pth')
```

---

## 📊 Evaluation

* Tracks:

  * Training loss
  * Training accuracy
  * Validation accuracy
* Uses test dataset for final evaluation

---

## 🛠️ Requirements

```txt
torch
torchvision
numpy
pandas
matplotlib
```

Install dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib
```

---

## ▶️ How to Run

1. Clone the repository
2. Upload the dataset (or link Kaggle dataset)
3. Open the notebook:

   ```bash
   jupyter notebook image-classifier.ipynb
   ```
4. Run all cells sequentially

---

## 🎯 Use Cases

* Smart agriculture systems
* Automated fruit quality inspection
* Supply chain quality monitoring
* Computer vision learning project

---

## 📌 Future Improvements

* Add data augmentation
* Experiment with deeper architectures (ResNet50, EfficientNet)
* Add confusion matrix & detailed metrics
* Convert notebook to a Python training script
* Deploy using Flask / FastAPI

---

## 🙌 Acknowledgements

* Kaggle for dataset hosting
* PyTorch & TorchVision teams
* ResNet architecture by Microsoft Research

### [Dataset Link](https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten)
