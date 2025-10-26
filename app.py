import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

st.title("Weather Prediction from Sky Images")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('weather_model.h5')
    return model

model = load_model()

class_names = ['Cloudy', 'Rain', 'Shine', 'Sunrise']  # Update if your class order differs

uploaded_file = st.file_uploader("Upload a sky image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(128, 128))
    st.image(img, caption='Uploaded Image', use_container_width=True)


    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)

    prediction = model.predict(x)

    st.write("Model raw output:", prediction)
    st.write("Output shape:", prediction.shape)

    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    st.write(f"Prediction: **{predicted_class}** with confidence {confidence:.2f}")
