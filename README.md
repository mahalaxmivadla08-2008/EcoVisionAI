
# EcoVision AI – Automated Waste Classification

## Project Overview
EcoVision AI is a deep learning application that classifies waste images into 12 categories using a pretrained MobileNetV2 model.

## Waste Categories
- Battery
- Biological
- Brown Glass
- Cardboard
- Clothes
- Green Glass
- Metal
- Paper
- Plastic
- Shoes
- Trash
- White Glass

## Technology Stack
- Python
- TensorFlow
- MobileNetV2
- Streamlit
- NumPy
- Pillow

## Dataset
Garbage Classification Dataset from Kaggle:
https://www.kaggle.com/datasets/mostafaabla/garbage-classification

Total images: 15,515

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 94.76% |
| Validation Accuracy | 94.16% |
| Test Accuracy | 94.20% |
| Test Loss | 0.1946 |
| Weighted F1-score | 94.17% |

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Upload a waste image to receive its predicted category and confidence score.

## Model Architecture
MobileNetV2 with ImageNet pretrained weights, Global Average Pooling, Dropout, and a 12-class Softmax output layer.

## Project Type
Bleep Education Internship – Week 2  
Project ID: DL-01 – Automated Waste Classification
## Sample Prediction Test

- Uploaded Image: Plastic water bottle
- Predicted Category: Plastic
- Confidence: 99.80%

The model successfully classified the uploaded real-world image.