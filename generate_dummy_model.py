import torch
import torch.nn as nn
from torchvision import models

print("Generating dummy model...")
model = models.densenet121(weights=None)

original_conv = model.features.conv0
model.features.conv0 = nn.Conv2d(
    1, original_conv.out_channels, kernel_size=original_conv.kernel_size,
    stride=original_conv.stride, padding=original_conv.padding, bias=False
)

num_ftrs = model.classifier.in_features
model.classifier = nn.Linear(num_ftrs, 1) 

torch.save(model.state_dict(), "best_cspine_model.pth")
print("Saved dummy model to best_cspine_model.pth")
