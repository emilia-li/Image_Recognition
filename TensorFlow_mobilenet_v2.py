##pip install tensorflow

import tensorflow as tf
import numpy as np
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import decode_predictions, preprocess_input

# Load pre-trained model
model = mobilenet_v2.MobileNetV2(weights='imagenet')

# Load and preprocess your image
img_path = 'C:/Users/dongy/Python/Image Recognition/Mycenaean_stirrup_vase_Louvre_AO19201.jpg'  # Replace with your image path
img = image.load_img(img_path, target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

# Predict
preds = model.predict(x)
decoded_preds = decode_predictions(preds, top=10)[0]

# Show predictions
print("Top predictions:")
for label_id, label, confidence in decoded_preds:
    print(f"{label}: {confidence * 100:.2f}%")


