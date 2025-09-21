# Disaster Image Classification Using CNN

## Overview

This project implements a **Convolutional Neural Network (CNN)** to classify disaster images into four categories:

* Cyclone
* Earthquake
* Flood
* Wildfire

The model leverages **data augmentation** and **deep learning techniques** to improve accuracy and generalization.

---

## Features

* Automatically labels images based on folder structure.
* Applies **data augmentation**: rotation, shifting, zoom, shear, horizontal & vertical flips.
* Normalizes image pixel values for better training stability.
* Trains a CNN with multiple convolutional and pooling layers.
* Uses **dropout** to prevent overfitting.
* Evaluates performance on a validation dataset.
* Visualizes predictions with actual images and predicted classes.

---

## Dataset Structure

The dataset is organized into **training** and **validation (test)** folders. Each folder contains subfolders for each class:

* `train/` → cyclone, earthquake, flood, wildfire
* `test/` → cyclone, earthquake, flood, wildfire

Each subfolder contains images of that disaster type.

---

## Workflow

1. **Load Data** – Images are loaded from the directories and resized to a uniform size.
2. **Data Augmentation** – Images are randomly transformed to create variations and improve model generalization.
3. **Model Building** – A CNN is constructed with convolutional layers for feature extraction, pooling layers to reduce dimensionality, and dense layers for classification.
4. **Training** – The model is trained on the training dataset while monitoring performance on validation data.
5. **Evaluation** – After training, the model’s accuracy and loss are measured on the validation set.
6. **Prediction & Visualization** – Sample images are passed through the model to predict the disaster class, and results are displayed alongside the images.
7. **Saving Class Labels** – Class names are stored for later use during predictions.

---

## Key Concepts

* **Convolutional Layers**: Extract patterns and features from images.
* **Pooling Layers**: Reduce the size of feature maps and focus on the most important information.
* **Dropout**: Randomly deactivates neurons during training to prevent overfitting.
* **Data Augmentation**: Artificially increases dataset diversity by applying transformations.
* **Normalization**: Rescales pixel values to a standard range to improve training stability.
* **Validation Data**: Helps monitor the model’s performance during training and detect overfitting.


