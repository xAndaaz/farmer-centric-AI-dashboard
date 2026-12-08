"""Crop disease inference (EfficientNetV2-S, 17 classes).

torch/timm are imported lazily so the rest of the app (and the unit tests for
the pure-python helpers) work even when they are not installed.
"""
import re
from pathlib import Path
from typing import Dict, List, Tuple

import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME = "tf_efficientnetv2_s"
MODEL_FILENAME = "EfficientNetV2-Small_best_model.pth"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / MODEL_FILENAME

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Below this top-1 probability we do not trust the diagnosis.
CONFIDENCE_THRESHOLD = 0.60

# MUST match the training label order. The training script builds the mapping
# from sorted(glob(root/*/*)), i.e. alphabetical folder names, and this list
# is already in that order.
CLASS_NAMES: List[str] = [
    "Corn___Common_Rust",
    "Corn___Gray_Leaf_Spot",
    "Corn___Healthy",
    "Corn___Northern_Leaf_Blight",
    "Potato___Early_Blight",
    "Potato___Healthy",
    "Potato___Late_Blight",
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast",
    "Rice___Neck_Blast",
    "Sugarcane__Bacterial_Blight",
    "Sugarcane__Healthy",
    "Sugarcane__Red_Rot",
    "Wheat___Brown_Rust",
    "Wheat___Healthy",
    "Wheat___Yellow_Rust",
]


# ---------------------------------------------------------------------------
# Pure helpers (no torch needed)
# ---------------------------------------------------------------------------
def parse_label(label: str) -> Tuple[str, str]:
    """'Sugarcane__Red_Rot' -> ('Sugarcane', 'Red Rot').

    Class folders use 3 underscores for most crops but only 2 for Sugarcane,
    so split on any run of 2+ underscores.
    """
    parts = re.split(r"_{2,}", label, maxsplit=1)
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[0].replace("_", " "), parts[1].replace("_", " ")
    return "Unknown Crop", label.replace("_", " ")


def is_healthy(label: str) -> bool:
    return "healthy" in label.lower()


def weights_available() -> bool:
    return MODEL_PATH.is_file()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Build the architecture and load fine-tuned weights (CPU).

    Raises FileNotFoundError if the weights file is missing.
    """
    import timm
    import torch

    if not weights_available():
        raise FileNotFoundError(str(MODEL_PATH))

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(CLASS_NAMES))
    # weights_only=True: only tensors are unpickled, so a tampered .pth cannot run code
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_image(image_file, model, top_k: int = 3) -> List[Dict]:
    """Return the top_k predictions as [{'label', 'probability'}, ...], best first."""
    import torch
    from PIL import Image, ImageOps
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    image = Image.open(image_file)
    image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos carry rotation in EXIF
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]

    k = min(top_k, len(CLASS_NAMES))
    top_probs, top_idx = torch.topk(probs, k)
    return [
        {"label": CLASS_NAMES[i], "probability": float(p)}
        for p, i in zip(top_probs.tolist(), top_idx.tolist())
    ]
