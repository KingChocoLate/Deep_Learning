# Apple Leaf Disease Classification

Unlike single-label classification, an apple leaf can exhibit multiple diseases simultaneously. I developed this project to explore multi-label classification using EfficientNet-B4 and PyTorch.

## Dataset

I used the Plant Pathology 2021 – FGVC8 dataset, which contains six labels.

- Complex
- Frog eye leaf spot
- Healthy
- Powdery mildew
- Rust
- Scab

I used iterative stratification to preserve the distribution of labels across the training, validation and test sets.

| Split | Proportion |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Test | 10% |

## Model and training

| Configuration | Value |
|---|---|
| Architecture | EfficientNet-B4 |
| Pretrained weights | ImageNet |
| Input size | 380 × 380 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | BCEWithLogitsLoss |
| Epochs | 10 |
| Decision threshold | 0.35 |

I froze the pretrained backbone and replaced the classification layer with six outputs.

I calculated positive class weights from the training labels to account for class imbalance. I also experimented with different decision thresholds to examine their effect on precision and recall. The current model uses a threshold of 0.35.  

## Evaluation

- Micro and macro F1 scores
- Precision and recall
- Per-label classification report
- Multi-label confusion matrices

## Run locally

Install the dependencies.

```bash
pip install -r requirements.txt
```

Run the Streamlit application.

```bash
streamlit run streamlit_demo/app.py
```

## Training and evaluation

Place the extracted dataset under `dataset/`, including `train.csv` and `train_images/`.

```bash
python prepare_data.py
python training.py
python test_models.py
```  

## Saved model

The evaluation script and Streamlit application use
`saved_models/multilabel_model_pos_weights_added.pth`.  

## Related project

[Tomato Leaf Disease Classification](https://github.com/KingChocoLate/Deep_Learning/tree/Image_Classification)
