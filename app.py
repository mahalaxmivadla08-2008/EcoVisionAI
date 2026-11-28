
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="EcoVision AI",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ EcoVision AI")
st.subheader("Automated Waste Classification")
st.write("Upload a waste image to identify its category.")

# Load trained model and class names
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "ecovision_mobilenetv2.keras"
    )

    with open("class_names.json", "r") as file:
        class_names = json.load(file)

    return model, class_names

try:
    model, class_names = load_model()
    st.success("AI model loaded successfully!")

    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("Classify Waste"):
            with st.spinner("Analyzing image..."):
                image = image.resize((224, 224))
                image_array = np.array(image, dtype=np.float32)

                image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
                    image_array
                )

                image_array = np.expand_dims(image_array, axis=0)

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))
                predicted_class = class_names[predicted_index]
                confidence = float(predictions[predicted_index]) * 100

            st.success("Classification completed!")

            st.subheader("Prediction Result")
            st.write(f"**Waste Category:** {predicted_class}")
            st.write(f"**Confidence:** {confidence:.2f}%")

            st.subheader("Category Probabilities")

            for name, score in zip(class_names, predictions):
                st.write(f"{name}: {score * 100:.2f}%")
                st.progress(float(score))

except Exception as error:
    st.error(f"Application error: {error}")
