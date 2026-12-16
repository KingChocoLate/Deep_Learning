# Plant Disease Classification

Two independent projects I developed while learning deep learning with PyTorch. I implemented the training and evaluation pipelines for both projects and built Streamlit applications to test the trained models.

## Projects

| Project | Classification | Architecture | Dataset |
|---|---|---|---|
| [Tomato Leaf Disease](https://github.com/KingChocoLate/Deep_Learning/tree/Image_Classification) | Single-label | ResNet18 | PlantVillage |
| [Apple Leaf Disease](https://github.com/KingChocoLate/Deep_Learning/tree/Multilabel_Classification) | Multi-label | EfficientNet-B4 | Plant Pathology 2021 – FGVC8 |  

## Live demos 
- [Tomato Leaf Disease](https://tomato-leaves-disease.streamlit.app/)
- [Apple Leaf Disease](https://multilabel-classification-by-odom.streamlit.app/)

## Tomato Leaf Disease Classification

I froze the pretrained ResNet18 backbone and trained a new classification layer to distinguish ten tomato leaf categories.

- Applied transfer learning and data augmentation.
- Evaluated classification accuracy and analyzed misclassifications using a confusion matrix.
- Developed a Streamlit application for image-based predictions.

[Source code](https://github.com/KingChocoLate/Deep_Learning/tree/Image_Classification) · [Training](https://github.com/KingChocoLate/Deep_Learning/blob/Image_Classification/src/train.py) · [Streamlit application](https://github.com/KingChocoLate/Deep_Learning/blob/Image_Classification/app.py)

## Apple Leaf Disease Classification

An apple leaf can exhibit multiple diseases simultaneously. I used EfficientNet-B4 to predict six labels independently.

- Implemented a custom PyTorch dataset and multi-label stratified splitting.
- Used weighted binary cross-entropy to address class imbalance.
- Experimented with prediction thresholds and evaluated micro and macro F1 scores.

[Source code](https://github.com/KingChocoLate/Deep_Learning/tree/Multilabel_Classification) · [Training](https://github.com/KingChocoLate/Deep_Learning/blob/Multilabel_Classification/training.py) · [Evaluation](https://github.com/KingChocoLate/Deep_Learning/blob/Multilabel_Classification/test_models.py) · [Streamlit application](https://github.com/KingChocoLate/Deep_Learning/blob/Multilabel_Classification/streamlit_demo/app.py)

## Setup

Each project has its own branch, dependencies and dataset preparation script.

### Tomato leaf classification

```bash
git clone --branch Image_Classification --single-branch \
  https://github.com/KingChocoLate/Deep_Learning.git tomato-classification

cd tomato-classification
python -m pip install -r requirements.txt
streamlit run app.py
```

### Apple leaf classification

```bash
git clone --branch Multilabel_Classification --single-branch \
  https://github.com/KingChocoLate/Deep_Learning.git apple-classification

cd apple-classification
python -m pip install -r requirements.txt
streamlit run streamlit_demo/app.py
```

Run each example from a separate working directory. Both projects use a local `dataset` folder with different structures.

See the README in each branch for dataset preparation and training instructions.
