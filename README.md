# Plant disease classification in PyTorch

I built these two projects to learn how to train and evaluate image classifiers. Each project has its own branch and Streamlit app.

| Project | Prediction | Evaluation |
| --- | --- | --- |
| [Tomato leaves](https://github.com/KingChocoLate/Deep_Learning/tree/Image_Classification) | ResNet18 predicts one of ten PlantVillage classes. | Accuracy and confusion matrix |
| [Apple leaves](https://github.com/KingChocoLate/Deep_Learning/tree/Multilabel_Classification) | EfficientNet-B4 predicts six labels independently. | Micro F1, macro F1 and per-label errors |

For tomato leaves, I looked at which diseases the model confused with one another. For apple leaves, several diseases can occur together, so I looked at how the decision threshold affected precision and recall.

## Open a project

- **Tomato** — [Training](https://github.com/KingChocoLate/Deep_Learning/blob/Image_Classification/src/train.py) · [Streamlit app](https://github.com/KingChocoLate/Deep_Learning/blob/Image_Classification/app.py)
- **Apple** — [Training](https://github.com/KingChocoLate/Deep_Learning/blob/Multilabel_Classification/training.py) · [Evaluation](https://github.com/KingChocoLate/Deep_Learning/blob/Multilabel_Classification/test_models.py) · [Streamlit app](https://github.com/KingChocoLate/Deep_Learning/blob/Multilabel_Classification/streamlit_demo/app.py)

Use a separate working directory for each project to avoid dataset conflicts.

---
## Websites  

For Tomato leaves Classification : [tomato-leaves-disease.streamlit.app](https://tomato-leaves-disease.streamlit.app/)  
For Apple leaves Multilabel Classification : [multilabel-classification-by-odom.streamlit.app](https://multilabel-classification-by-odom.streamlit.app/)
