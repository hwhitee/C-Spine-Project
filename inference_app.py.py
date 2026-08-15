import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
import numpy as np
import cv2
from monai.visualize import GradCAM
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="C-Spine Fracture Detector", layout="wide")
st.title("🩺 Cervical Spine Fracture Detection")
st.write("Upload a lateral or AP cervical spine X-ray (PNG, JPG, or JPEG format) to check for fractures.")

@st.cache_resource
def load_model(weights_path="best_cspine_model.pth"):
    """
    Loads the DenseNet121 model architecture and pre-trained weights.
    Cached by Streamlit so it doesn't reload on every button click.
    """
    model = models.densenet121(weights=None)
    
    # Modify first layer for 1-channel grayscale
    original_conv = model.features.conv0
    model.features.conv0 = nn.Conv2d(
        1, original_conv.out_channels, kernel_size=original_conv.kernel_size,
        stride=original_conv.stride, padding=original_conv.padding, bias=False
    )
    
    # Modify classification head for binary output
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, 1) 
    
    # Load trained weights
    try:
        model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
        model.eval()
        return model
    except FileNotFoundError:
        st.error(f"Could not find model weights at `{weights_path}`. Please train the model first or provide the correct path.")
        return None

def apply_clahe(image):
    """Applies Contrast Limited Adaptive Histogram Equalization"""
    image_uint8 = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image_uint8)

def preprocess_image(uploaded_file):
    """Reads a standard image file and formats it for the model."""
    try:
        # Read the image using PIL and convert directly to Grayscale ('L')
        image = Image.open(uploaded_file).convert('L')
        img = np.array(image, dtype=np.float32)
        
        # Apply CLAHE to enhance bony structures
        img = apply_clahe(img)
        
        # Normalize and add channel/batch dimensions -> Shape: (1, 1, H, W)
        img_normalized = img.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        return img_tensor, img
    except Exception as e:
        st.error(f"Error processing image file: {e}")
        return None, None

def generate_gradcam_image(model, image_tensor, orig_img):
    """Generates the Grad-CAM heatmap and overlays it on the original image."""
    target_layer = "features.denseblock4.denselayer16.conv2"
    cam = GradCAM(nn_module=model, target_layers=target_layer)
    
    result = cam(x=image_tensor, class_idx=None) 
    heatmap = result.squeeze().cpu().detach().numpy()
    
    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)
        
    orig_img_uint8 = cv2.normalize(orig_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    orig_img_color = cv2.cvtColor(orig_img_uint8, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(orig_img_color, 0.6, heatmap_color, 0.4, 0)
    
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

model = load_model()

uploaded_file = st.file_uploader("Upload an X-ray image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None and model is not None:
    st.write("Processing image...")
    
    image_tensor, orig_img = preprocess_image(uploaded_file)
    
    if image_tensor is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original X-ray")
            st.image(orig_img, use_container_width=True, clamp=True, channels="GRAY")
            
        with st.spinner("Running Inference and Generating AI Explainability Map..."):
            # 1. Run Inference
            with torch.no_grad():
                output = model(image_tensor)
                probability = torch.sigmoid(output).item()
            
            # 2. Run Grad-CAM
            gradcam_overlay = generate_gradcam_image(model, image_tensor, orig_img)
            
        with col2:
            st.subheader("AI Focus Area (Grad-CAM)")
            st.image(gradcam_overlay, use_container_width=True)
            
        # Display Results
        st.markdown("---")
        st.subheader("Diagnostic Prediction")
        
        if probability >= 0.5:
            st.error(f"⚠️ **High Risk of Fracture/Pathology Detected** (Confidence: {probability:.2%})")
            st.write("The heatmap indicates the area of the scan the AI found most indicative of a fracture.")
        else:
            st.success(f"✅ **Scan Appears Normal** (Fracture Probability: {probability:.2%})")