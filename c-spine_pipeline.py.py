import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import pydicom
import cv2
from torchvision import models
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, balanced_accuracy_score
import matplotlib.pyplot as plt

# MONAI is used for robust medical transforms and explainability
from monai.transforms import (
    Compose,
    RandRotate,
    RandAffine,
    RandGaussianNoise,
    EnsureType
)
from monai.visualize import GradCAM

# ==========================================
# 1. DATA LOADING AND PREPROCESSING
# ==========================================
class CervicalSpineDataset(Dataset):
    """
    Custom Dataset for loading Cervical Spine DICOM X-rays.
    Handles raw .dcm files, applies DICOM rescale intercept/slope, 
    and applies bone windowing/CLAHE for optimal anatomical contrast.
    """
    def __init__(self, csv_file, img_dir, transform=None):
        """
        Args:
            csv_file (str): Path to metadata CSV containing 'StudyInstanceUID' and 'fracture_status'.
            img_dir (str): Directory with all the DICOM images.
            transform (callable, optional): Optional MONAI transform to be applied on a sample.
        """
        self.metadata = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.metadata)

    def apply_clahe(self, image):
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).
        CLINICAL RATIONALE: Crucial for enhancing cortical bone margins (fracture lines) 
        and visualizing prevertebral soft tissue swelling, which is a secondary sign of trauma.
        """
        # Normalize to 0-255 for OpenCV CLAHE application
        image_uint8 = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image_uint8)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.metadata.iloc[idx]
        dcm_path = os.path.join(self.img_dir, str(row['StudyInstanceUID']) + '.dcm')
        label = float(row['fracture_status']) # 0.0 = Normal, 1.0 = Fracture

        # Read DICOM using pydicom
        try:
            dcm = pydicom.dcmread(dcm_path)
            img = dcm.pixel_array.astype(np.float32)
        except Exception as e:
            raise IOError(f"Error reading DICOM file {dcm_path}: {e}")

        # Apply Rescale Slope and Intercept for true Hounsfield/Pixel Unit representation
        slope = getattr(dcm, 'RescaleSlope', 1.0)
        intercept = getattr(dcm, 'RescaleIntercept', 0.0)
        img = img * slope + intercept

        # Apply CLAHE to enhance bony structures
        img = self.apply_clahe(img)
        
        # Normalize to [0, 1] range for the neural network
        img = img.astype(np.float32) / 255.0
        
        # Add channel dimension (C, H, W) for PyTorch (1, H, W) since it's grayscale
        img = np.expand_dims(img, axis=0)

        # Apply spatial augmentations if any
        if self.transform:
            img = self.transform(img)

        return torch.tensor(img, dtype=torch.float32), torch.tensor([label], dtype=torch.float32)

def get_transforms():
    """
    Returns train and validation augmentations using MONAI.
    CLINICAL NOTE: Horizontal flipping (RandFlip) is STRICTLY DISABLED. 
    In lateral C-spine X-rays, the anterior-posterior anatomical orientation is fixed.
    Flipping would distort the prevertebral soft tissue line and spinous process alignment landmarks,
    leading the model to learn physically impossible anatomical relationships.
    """
    train_transforms = Compose([
        # Max rotation of approx +/- 10 degrees (0.1745 radians)
        RandRotate(range_x=0.1745, prob=0.5), 
        # Slight scaling and translation to simulate patient positioning variance
        RandAffine(scale_range=(0.9, 1.1), translate_range=(10, 10), prob=0.5),
        # Mild noise to simulate different sensor noise profiles
        RandGaussianNoise(prob=0.3),
        EnsureType()
    ])
    
    val_transforms = Compose([
        EnsureType()
    ])
    
    return train_transforms, val_transforms


# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================
def create_model():
    """
    Loads a pretrained DenseNet121, modifies the first conv layer for 1-channel grayscale,
    and updates the classifier head for binary classification.
    DenseNet is highly effective for medical imaging due to feature reuse and gradient flow.
    """
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    
    # Modify first layer to accept 1 channel instead of 3
    # We sum the weights across the RGB channels to preserve the pre-trained feature extraction
    original_conv = model.features.conv0
    model.features.conv0 = nn.Conv2d(
        1, original_conv.out_channels, kernel_size=original_conv.kernel_size,
        stride=original_conv.stride, padding=original_conv.padding, bias=False
    )
    with torch.no_grad():
        model.features.conv0.weight[:] = torch.sum(original_conv.weight, dim=1, keepdim=True)

    # Modify classification head for Binary Output (Fracture vs. Normal)
    num_ftrs = model.classifier.in_features
    # Outputting 1 logit to be used with BCEWithLogitsLoss
    model.classifier = nn.Linear(num_ftrs, 1) 
    
    return model


# ==========================================
# 3. CLINICAL EVALUATION METRICS
# ==========================================
def calculate_clinical_metrics(y_true, y_pred_probs, threshold=0.5):
    """
    Calculates essential clinical metrics. 
    In medical imaging, raw accuracy is misleading due to class imbalance.
    Sensitivity (Recall) is vital for not missing fractures (minimizing false negatives).
    """
    y_pred_binary = (y_pred_probs >= threshold).astype(int)
    
    # Handle edge cases where only one class is present in a batch
    if len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_pred_probs)
    else:
        auc = float('nan')
        
    # Extract True Negatives, False Positives, False Negatives, True Positives
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred_binary)
    
    return auc, sensitivity, specificity, f1, bal_acc


# ==========================================
# 4. TRAINING ENGINE & LOSS
# ==========================================
def train_model(train_loader, val_loader, model, device, num_epochs=30, pos_weight_val=5.0):
    """
    Full training loop utilizing AdamW, ReduceLROnPlateau, and Weighted BCE Loss.
    """
    # BCE with pos_weight to handle class imbalance (fewer fractures than normal scans)
    # pos_weight = (Number of Negative Samples) / (Number of Positive Samples)
    pos_weight = torch.tensor([pos_weight_val]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Optimizer and Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)
    
    best_auc = 0.0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # ---------------- Validation Phase ----------------
        model.eval()
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images)
                
                # Apply sigmoid to convert logits to probabilities [0, 1]
                probs = torch.sigmoid(outputs).cpu().numpy()
                val_preds.extend(probs)
                val_labels.extend(labels.numpy())
                
        val_preds = np.array(val_preds)
        val_labels = np.array(val_labels)
        
        # Calculate metrics
        auc, sens, spec, f1, bal_acc = calculate_clinical_metrics(val_labels, val_preds)
        
        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_train_loss:.4f}")
        print(f"Val AUC: {auc:.4f} | Sens (Recall): {sens:.4f} | Spec: {spec:.4f} | F1: {f1:.4f} | Bal.Acc: {bal_acc:.4f}")
        
        # Step the scheduler based on Validation AUC
        if not np.isnan(auc):
            scheduler.step(auc)
        
        # Model Checkpointing based on AUC
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), 'best_cspine_model.pth')
            print(f"=> Saved new best model with AUC: {best_auc:.4f}")
            
    print("Training Complete.")
    return model


# ==========================================
# 5. EXPLAINABILITY (XAI - Grad-CAM)
# ==========================================
def generate_gradcam(model, image_tensor, device, save_path="gradcam_overlay.png"):
    """
    Generates a Grad-CAM overlay for a given lateral neck X-ray.
    Visualizes where the network is looking (e.g., C1-C7 vertebral bodies, spinous processes).
    Crucial for clinical trust to ensure the model isn't learning spurious correlations (like chest tubes).
    """
    model.eval()
    image_tensor = image_tensor.to(device)
    
    # Target the last dense block in DenseNet121 before the classification head
    target_layer = "features.denseblock4.denselayer16.conv2"
    
    cam = GradCAM(nn_module=model, target_layers=target_layer)
    
    # Generate the class activation map
    # class_idx=None defaults to the class with the highest predicted score
    result = cam(x=image_tensor, class_idx=None) 
    heatmap = result.squeeze().cpu().numpy()
    
    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)
    
    # Prepare original image for overlay
    orig_img = image_tensor.squeeze().cpu().numpy()
    orig_img = (orig_img * 255).astype(np.uint8)
    
    # Create colormap overlay
    heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    # Convert original grayscale image to BGR to merge with color heatmap
    orig_img_color = cv2.cvtColor(orig_img, cv2.COLOR_GRAY2BGR)
    
    # Overlay the heatmap onto the radiograph (60% original image, 40% heatmap)
    overlay = cv2.addWeighted(orig_img_color, 0.6, heatmap_color, 0.4, 0)
    
    # Plot and save
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("Grad-CAM: Cervical Spine Pathology Focus")
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Grad-CAM visualization saved to {save_path}")


# ==========================================
# 6. MAIN EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    # --- Hyperparameters & Config ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 16
    NUM_EPOCHS = 30
    
    # Directories (Replace with actual paths)
    TRAIN_CSV = "./data/train_metadata.csv"
    VAL_CSV = "./data/val_metadata.csv"
    IMG_DIR = "./data/dicom_files/"
    
    # Create Dummy CSV and directories for immediate runnable execution if they don't exist
    if not os.path.exists(TRAIN_CSV):
        print("Note: Update TRAIN_CSV, VAL_CSV, and IMG_DIR paths to point to your real datasets.")
    else:
        # 1. Transforms
        train_transforms, val_transforms = get_transforms()
        
        # 2. Datasets & DataLoaders
        train_dataset = CervicalSpineDataset(TRAIN_CSV, IMG_DIR, transform=train_transforms)
        val_dataset = CervicalSpineDataset(VAL_CSV, IMG_DIR, transform=val_transforms)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
        
        # Calculate Class Imbalance for BCE pos_weight
        num_positives = sum(train_dataset.metadata['fracture_status'] == 1)
        num_negatives = sum(train_dataset.metadata['fracture_status'] == 0)
        calculated_pos_weight = num_negatives / max(num_positives, 1)
        print(f"Dataset Imbalance -> Normal: {num_negatives}, Fractures: {num_positives}")
        print(f"Calculated pos_weight for Loss: {calculated_pos_weight:.2f}")

        # 3. Model Init
        model = create_model().to(DEVICE)
        
        # 4. Train Model
        print("Starting training pipeline...")
        trained_model = train_model(
            train_loader, 
            val_loader, 
            model, 
            DEVICE, 
            num_epochs=NUM_EPOCHS, 
            pos_weight_val=calculated_pos_weight
        )
        
        # 5. Explainability Test on a single sample
        print("Generating Explainability map for first validation sample...")
        sample_img, sample_label = val_dataset[0]
        # Add batch dimension
        sample_img_batch = sample_img.unsqueeze(0) 
        
        # Load best weights
        trained_model.load_state_dict(torch.load('best_cspine_model.pth'))
        
        generate_gradcam(trained_model, sample_img_batch, DEVICE, save_path="sample_gradcam.png")