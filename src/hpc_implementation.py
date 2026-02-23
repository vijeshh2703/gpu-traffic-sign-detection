import os
import pandas as pd
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# Confirmation
print("Libraries imported successfully.")

# Load the dataset
train_df = pd.read_csv("D:\\himym\\vit mail\\gtsrb\\Train.csv")  # Adjust the path to your train.csv
test_df = pd.read_csv('D:\\himym\\vit mail\\gtsrb\\Test.csv')    # Adjust the path to your test.csv

# Display the first few rows of the DataFrames
print("Train DataFrame:")
print(train_df.head())
print("\nTest DataFrame:")
print(test_df.head())

# Confirmation
print("Dataset loaded successfully.")

# Preprocess images
def load_images(dataframe, base_path):
    images = []
    labels = []
    for index, row in dataframe.iterrows():
        img_path = row['Path']  # Image path from DataFrame
        img = cv2.imread(os.path.join(base_path, img_path))  # Adjust the base path
        img = cv2.resize(img, (32, 32))  # Resize to 32x32
        images.append(img)
        labels.append(row['ClassId'])
    return np.array(images), np.array(labels)

# Load training and test images
base_path = "D:\\himym\\vit mail\\gtsrb"  # Adjust to your dataset's base path
X_train, y_train = load_images(train_df, base_path)
X_test, y_test = load_images(test_df, base_path)

# Normalize the images
X_train = X_train / 255.0
X_test = X_test / 255.0

# Display shapes of the loaded data
print(f'Loaded Train Images Shape: {X_train.shape}')
print(f'Train Labels Shape: {y_train.shape}')
print(f'Loaded Test Images Shape: {X_test.shape}')
print(f'Test Labels Shape: {y_test.shape}')

# Confirmation
print("Images preprocessed successfully.")

# Import necessary libraries
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Create an instance of ImageDataGenerator with augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Confirmation
print("ImageDataGenerator created successfully.")

num_classes = train_df['ClassId'].nunique()
print("Number of classes:", num_classes)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D

# Define the model architecture
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),  # Add dropout to prevent overfitting
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),  # Add dropout to prevent overfitting
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),  # Add dropout to prevent overfitting
    Dense(num_classes, activation='softmax')  # Ensure num_classes is defined
])

# Summary of the model
model.summary()

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',  # Use this if your labels are integers
              metrics=['accuracy'])

# Compile the model with sparse_categorical_crossentropy
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',  # Use this for integer-encoded labels
              metrics=['accuracy'])

from sklearn.model_selection import train_test_split

# Assuming X_train and y_train are already defined
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
print(y_val.shape)


# Train the model
history = model.fit(datagen.flow(X_train, y_train, batch_size=32),
                    validation_data=(X_val / 255.0, y_val),
                    epochs=20)  # Ensure early_stopping is defined if used
