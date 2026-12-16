# Tomato Leaf Disease Classification

This project classifies tomato leaf images into ten categories using a pretrained ResNet18. I developed it to practice transfer learning and understand the complete image classification pipeline in PyTorch.

## Dataset

I used ten tomato leaf categories from the PlantVillage dataset, including nine disease categories and one healthy category.

| Split | Proportion |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Test | 10% |

## Model and training

| Configuration | Value |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Epochs | 5 |

I froze the pretrained backbone and replaced the final fully connected layer with a ten-class classifier. Training images were augmented using random horizontal flips and rotations.

## Evaluation

I evaluated the classifier using test accuracy, a per-class classification report and a confusion matrix.

One of the most frequent errors was confusing late blight with early blight. The classifier predicted early blight for 15 test images labeled as late blight.

## Run locally

Install the dependencies.

```bash
pip install -r requirements.txt
```

Run the Streamlit application using the saved model.

```bash
streamlit run app.py
```

Alternatively, predict a single image from the terminal.

```bash
python src/predict.py
```

## Training

Place the original dataset under `kaggle_data/PlantVillage/`.

```bash
python src/prepare_dataset.py
python src/train.py
```

Training saves the model under `saved_models/`.

## Related project

[Apple Leaf Disease Classification](https://github.com/KingChocoLate/Deep_Learning/tree/Multilabel_Classification)
