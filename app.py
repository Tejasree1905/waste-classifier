
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

st.set_page_config(
    page_title="Waste Classification",
    page_icon="♻️",
    layout="centered"
)

# Waste categories (same order as training)
class_names = [
    'cardboard',
    'glass',
    'metal',
    'paper',
    'plastic',
    'trash'
]

# Image preprocessing
inference_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load trained model
@st.cache_resource
def load_model():

    model_files = [
        "waste_classifier_fp16.pth",
        "waste_classifier_resnet18.pth"
    ]

    model_path = next(
        (f for f in model_files if os.path.exists(f)),
        None
    )

    if model_path is None:
        raise FileNotFoundError(
            "Model file not found. Please upload "
            "waste_classifier_fp16.pth or "
            "waste_classifier_resnet18.pth"
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model


# App heading
st.title("♻️ Waste Classification App")

st.write(
    "Upload a waste image to identify its category "
    "using our trained ResNet-18 AI model."
)

st.info(
    "Supported categories: Cardboard, Glass, Metal, Paper, Plastic and Trash."
)

# Image upload
uploaded_file = st.file_uploader(
    "Choose a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Waste Image",
        use_container_width=True
    )

    if st.button("Classify Waste"):

        try:
            with st.spinner("Analyzing image..."):

                model = load_model()

                image_tensor = inference_transforms(
                    image
                ).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(
                        outputs[0], dim=0
                    )

                predicted_index = torch.argmax(
                    probabilities
                ).item()

                predicted_class = class_names[
                    predicted_index
                ]

                confidence = probabilities[
                    predicted_index
                ].item() * 100

            st.success("Classification Completed!")

            st.subheader("Prediction")

            st.markdown(
                f"### ♻️ {predicted_class.upper()}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("All Category Probabilities")

            results = {
                class_names[i]: float(probabilities[i])
                for i in range(len(class_names))
            }

            st.bar_chart(results)

        except Exception as e:
            st.error(f"Error: {e}")
