# Project: Melanoma Detective
# File: src/model_prediction.py
# Author: Bernadette Burks

from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

try:
    from .model_training import SimpleCNN as MelanomaCNN
except ImportError:  # Allows running this file directly from the src folder.
    from model_training import SimpleCNN as MelanomaCNN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "melanoma_cnn_model.safetensors"

# Keep inference preprocessing identical to the preprocessing used for training.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])


def load_model(model_path=DEFAULT_MODEL_PATH, device=None):
    """Load the CNN architecture and its Safetensors state dictionary."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    model = MelanomaCNN()
    state_dict = load_file(str(model_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def predict_image(model, image, device=None):
    """Return the predicted class index (0 or 1) for a PIL image or image path."""
    device = device or next(model.parameters()).device

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened_image:
            image = opened_image.convert("RGB")
    elif isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        raise TypeError("image must be a PIL Image or a filesystem path")

    image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(device)
    model.to(device)
    model.eval()

    with torch.no_grad():
        outputs = model(image_tensor)
        predicted = torch.argmax(outputs, dim=1)

    return predicted.item()


if __name__ == "__main__":
    image_path = PROJECT_ROOT / "assets" / "skin_lesion4.jpg"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device=device)
    predicted_class = predict_image(model, image_path, device)
    class_labels = {0: "Benign", 1: "Malignant"}
    print(f"Predicted class index: {predicted_class}")
    print(f"Predicted class label: {class_labels[predicted_class]}")
    print("Educational demonstration only; not a medical diagnosis.")
