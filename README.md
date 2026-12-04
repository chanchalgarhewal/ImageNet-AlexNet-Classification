\# ImageNet100 Image Classification Using AlexNet and Decision Tree



\## 1. Project Overview

This project focuses on image classification using the ImageNet100 dataset. It uses a Convolutional Neural Network (CNN) called AlexNet and compares its performance with a Decision Tree classifier.



A Streamlit web application is also developed to allow users to upload an image and view the predicted class.



\## 2. Objectives

\- To understand image classification using deep learning.

\- To preprocess and organize the ImageNet100 dataset.

\- To train an AlexNet model for 100 image classes.

\- To extract features using AlexNet.

\- To train a Decision Tree classifier using extracted features.

\- To compare the performance of both models.

\- To develop an interactive Streamlit application.



\## 3. Dataset

Dataset: ImageNet100



\- Number of classes: 100

\- Training images: 130,000

\- Validation images: 5,000

\- Image size: 224 × 224 pixels



\## 4. Technologies Used

\- Python

\- PyTorch

\- Torchvision

\- Scikit-learn

\- Streamlit

\- Matplotlib

\- Pillow



\## 5. Methodology



\### Data Preprocessing

Images are resized to 224 × 224 pixels, converted into tensors, and normalized using ImageNet mean and standard deviation.



\### AlexNet

AlexNet is a Convolutional Neural Network used for image classification. It learns image features through convolutional and fully connected layers.



\### Feature Extraction

The trained AlexNet model extracts 4096-dimensional features from images. These features are used as input to the Decision Tree classifier.



\### Decision Tree

A Decision Tree classifier is trained using the extracted AlexNet features to perform image classification.



\## 6. Model Comparison



Both models were evaluated on the same selected validation subset of 500 images.



| Model | Accuracy |

|---|---:|

| AlexNet | 47.80% |

| Decision Tree | 9.60% |



AlexNet achieved higher accuracy than the feature-based Decision Tree on this evaluation subset.



\## 7. Results

The model comparison graph is available in the Results folder.



\## 8. Streamlit Application

The project includes a Streamlit application where users can upload an image and view the model's prediction and confidence scores.



Run the application using:



```bash

python -m streamlit run Code/app.py

```



\## 9. Installation



Clone the repository:



```bash

git clone https://github.com/chanchalgarhewal/ImageNet-AlexNet-Classification.git

```



Install the required libraries:



```bash

pip install -r requirements.txt

```



Run the application:



```bash

python -m streamlit run Code/app.py

```



\## 10. Future Scope

\- Expand the project to 500 image classes.

\- Improve model accuracy.

\- Experiment with other deep learning architectures.

\- Improve feature extraction and classification performance.



\## 11. Author

Chanchal Garhewal



B.Tech – Computer Science and Engineering (AI \& ML)

## Live Demo

Try the deployed application here:

[ImageNet100 Image Classification – Streamlit App](https://imagenet-alexnet-classificat-rppdt5yrwbrbvhpxtt9eyh.streamlit.app/)

