import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="Apple Leaf Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# -------------------------------
# FILE PATHS
# -------------------------------
MODEL_PATH = "apple_disease_cnn.keras"
CLASS_PATH = "class_names.json"

# -------------------------------
# DISEASE REMEDIES
# -------------------------------
REMEDIES = {
    "Apple Brown_spot": [
        "Remove severely infected leaves.",
        "Maintain proper orchard hygiene.",
        "Avoid excess moisture on leaves.",
        "Consult an agricultural expert for suitable disease management."
    ],
    "Apple normal": [
        "Your leaf is classified as healthy.",
        "Maintain regular watering.",
        "Provide adequate sunlight.",
        "Monitor the plant regularly."
    ],
    "Apple black_spot": [
        "Remove and dispose of infected leaves.",
        "Keep the area around the tree clean.",
        "Avoid overhead watering.",
        "Consult an agricultural expert about suitable disease management."
    ]
}

# -------------------------------
# LOAD MODEL AND CLASS NAMES
# -------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as file:
        return json.load(file)

# -------------------------------
# SIDEBAR NAVIGATION
# -------------------------------
st.sidebar.title("🌿 Navigation")

page = st.sidebar.radio(
    "Choose a page",
    ["Home", "Detect Disease", "About Project"]
)

# -------------------------------
# HOME PAGE
# -------------------------------
if page == "Home":

    st.title("🌿 Apple Leaf Disease Detection System")

    st.subheader(
        "Image-Based Apple Plant Health Monitoring "
        "and Disease Diagnosis using Machine Learning"
    )

    st.image(
        "https://images.unsplash.com/photo-1560806887-1e4cd0b6cbd6",
        use_container_width=True
    )

    st.markdown("""
    ### Welcome!

    This project uses a Convolutional Neural Network (CNN)
    to identify apple leaf conditions from uploaded images.

    **Main Features:**

    - Upload an apple leaf image.
    - Detect possible leaf diseases.
    - Display prediction confidence.
    - Show disease probabilities.
    - Provide recommended remedies.

    Select **Detect Disease** from the sidebar to begin.
    """)

# -------------------------------
# DISEASE DETECTION PAGE
# -------------------------------
elif page == "Detect Disease":

    st.title("🌱 Apple Leaf Disease Detection")

    st.write(
        "Upload an apple leaf image to identify its possible condition."
    )

    uploaded_file = st.file_uploader(
        "Upload Apple Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Apple Leaf Image",
            width=350
        )

        if st.button("Detect Disease"):

            try:
                with st.spinner("Analyzing leaf image..."):

                    model = load_model()
                    class_names = load_classes()

                    target_height = model.input_shape[1]
                    target_width = model.input_shape[2]

                    resized_image = image.resize(
                    (target_width, target_height),
                    Image.Resampling.BILINEAR
                    )

                    image_array = np.array(
                        resized_image
                    ).astype("float32")

                    image_array = np.expand_dims(
                        image_array, axis=0
                    )

                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    predicted_index = int(
                        np.argmax(predictions)
                    )

                    disease_name = class_names[predicted_index]

                    confidence = float(
                        predictions[predicted_index] * 100
                    )

                st.success("Analysis completed!")

                st.subheader("🌿 Detection Result")

                st.write(
                    f"**Predicted Condition: {disease_name}**"
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                st.divider()

                st.subheader("📊 Disease Probabilities")

                for name, probability in zip(
                    class_names, predictions
                ):

                    percentage = float(probability * 100)

                    st.write(
                        f"**{name}: {percentage:.2f}%**"
                    )

                    st.progress(
                        min(max(percentage / 100, 0.0), 1.0)
                    )

                st.divider()

                st.subheader("🌱 Recommended Remedies")

                for remedy in REMEDIES.get(
                    disease_name,
                    ["Consult an agricultural expert."]
                ):
                    st.write("✅ " + remedy)

                st.caption(
                    "This is an AI-based prediction, "
                    "not a confirmed agricultural diagnosis."
                )

            except Exception as error:

                st.error(
                    f"Prediction Error: {error}"
                )

# -------------------------------
# ABOUT PROJECT PAGE
# -------------------------------
elif page == "About Project":

    st.title("📘 About the Project")

    st.markdown("""
    ### Project Title

    Image-Based Plant Health Monitoring and Disease
    Diagnosis System using Machine Learning.

    ### Technology Used

    - Python
    - Convolutional Neural Network (CNN)
    - TensorFlow and Keras
    - NumPy
    - Streamlit
    - Google Colab

    ### Objective

    To develop an image-based system that identifies
    apple leaf conditions using a trained CNN model.

    ### Classification Categories

    1. Apple Brown Spot
    2. Apple Normal
    3. Apple black Spot

    ### Working Process

    1. Upload an apple leaf image.
    2. Preprocess the image.
    3. Pass the image to the trained CNN model.
    4. Predict the leaf condition.
    5. Display prediction probabilities.
    6. Show recommended remedies.
    """)
