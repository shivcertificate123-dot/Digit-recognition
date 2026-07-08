import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

model = tf.keras.models.load_model('mnist_cnn.h5')

def predict_digit(image):
    # Preprocess the image
    img = ImageOps.grayscale(image)
    img = img.resize((28, 28))
    img_array = np.asarray(img)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array = np.expand_dims(img_array, axis=-1) # Add channel dimension for CNN
    
    # Make prediction
    predictions = model.predict(img_array)
    predicted_digit = np.argmax(predictions[0])
    return predicted_digit


st.write("Upload an image of a handwritten digit (0-9)")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    st.write("Classifying...")
    
    # Get prediction
    digit = predict_digit(image)
    st.success(f"The predicted digit is: {digit}")
