import logging
from typing import Dict, Any, Optional, Union, List, Tuple
import os
import json
import io
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import numpy as np
from PIL import Image

from ..models.schemas import ModelPrediction

logger = logging.getLogger(__name__)

# Base directory for rice disease models
MODELS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "rice_disease")
)

FALLBACK_CLASSES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Rice Leaf",
    "Leaf Blast",
    "Leaf scald",
    "Sheath Blight"
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def create_model(architecture: str, num_classes: int) -> nn.Module:
    """Instantiates model architecture with appropriate classification head."""
    if architecture == "MobileNetV3-Large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif architecture == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        # Default fallback to MobileNetV3-Large
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


class MLService:
    """
    Rice Leaf Disease Classification ML Service.
    Serves inference on trained MobileNetV3-Large and EfficientNet-B0 models.
    Supports live query of training metrics, confusion matrix, and training progress.
    """
    MODEL_VERSION = "v2.0-PyTorch-TransferLearning"
    CLASSES = FALLBACK_CLASSES

    def __init__(self):
        self.device = torch.device("cpu")
        self.classes: List[str] = FALLBACK_CLASSES
        self.CLASSES = self.classes
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.architecture_name = "MobileNetV3-Large"
        
        self.best_model: Optional[nn.Module] = None
        self.mobilenet_model: Optional[nn.Module] = None
        self.efficientnet_model: Optional[nn.Module] = None
        
        self.best_model_loaded = False
        self.mobilenet_loaded = False
        self.efficientnet_loaded = False

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

        self.reload_models()

    def reload_models(self) -> bool:
        """Loads or reloads trained model checkpoints from disk."""
        # 1. Load class names if present
        class_names_path = os.path.join(MODELS_DIR, "class_names.json")
        if os.path.exists(class_names_path):
            try:
                with open(class_names_path, "r") as f:
                    data = json.load(f)
                    self.classes = data.get("class_names", FALLBACK_CLASSES)
                    self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
                    logger.info(f"Loaded {len(self.classes)} classes from {class_names_path}")
            except Exception as e:
                logger.warning(f"Could not read class names: {e}")

        num_classes = len(self.classes)

        # 2. Try loading best_model.pth
        best_model_path = os.path.join(MODELS_DIR, "best_model.pth")
        if os.path.exists(best_model_path):
            try:
                checkpoint = torch.load(best_model_path, map_location=self.device)
                arch = checkpoint.get("architecture", "MobileNetV3-Large")
                self.architecture_name = arch
                if "class_names" in checkpoint:
                    self.classes = checkpoint["class_names"]
                    self.CLASSES = self.classes
                    self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
                
                self.best_model = create_model(arch, len(self.classes))
                state_dict = checkpoint.get("state_dict", checkpoint)
                self.best_model.load_state_dict(state_dict)
                self.best_model.eval()
                self.best_model_loaded = True
                logger.info(f"Successfully loaded best model ({arch}) from {best_model_path}")
            except Exception as e:
                logger.error(f"Failed to load best_model.pth: {e}")

        # 3. Try loading individual model checkpoints if available
        mobilenet_path = os.path.join(MODELS_DIR, "mobilenet_v3_large.pth")
        if os.path.exists(mobilenet_path):
            try:
                self.mobilenet_model = create_model("MobileNetV3-Large", num_classes)
                sd = torch.load(mobilenet_path, map_location=self.device)
                self.mobilenet_model.load_state_dict(sd)
                self.mobilenet_model.eval()
                self.mobilenet_loaded = True
            except Exception as e:
                logger.warning(f"Failed to load MobileNetV3 weights: {e}")

        efficientnet_path = os.path.join(MODELS_DIR, "efficientnet_b0.pth")
        if os.path.exists(efficientnet_path):
            try:
                self.efficientnet_model = create_model("EfficientNet-B0", num_classes)
                sd = torch.load(efficientnet_path, map_location=self.device)
                self.efficientnet_model.load_state_dict(sd)
                self.efficientnet_model.eval()
                self.efficientnet_loaded = True
            except Exception as e:
                logger.warning(f"Failed to load EfficientNet-B0 weights: {e}")

        # Fallback initialization if no checkpoint exists yet
        if not self.best_model_loaded:
            self.best_model = create_model(self.architecture_name, num_classes)
            self.best_model.eval()

        if not self.mobilenet_loaded:
            self.mobilenet_model = create_model("MobileNetV3-Large", num_classes)
            self.mobilenet_model.eval()

        if not self.efficientnet_loaded:
            self.efficientnet_model = create_model("EfficientNet-B0", num_classes)
            self.efficientnet_model.eval()

        return self.best_model_loaded

    def preprocess_image(self, image_input: Union[bytes, Image.Image, np.ndarray]) -> torch.Tensor:
        """
        Preprocesses raw image bytes, PIL Image, or OpenCV NumPy array into normalized [1, 3, 224, 224] tensor.
        """
        if isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 3 and image_input.shape[2] == 3:
                img = Image.fromarray(image_input[:, :, ::-1])
            else:
                img = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            img = image_input.convert("RGB")
        else:
            raise ValueError("Unsupported image input type")

        tensor = self.transform(img).unsqueeze(0).float()
        return tensor

    def predict(self, image_input: Union[bytes, Image.Image, np.ndarray]) -> ModelPrediction:
        """
        Executes disease classification using the best trained model.
        """
        # Reload models if not yet loaded from disk
        if not self.best_model_loaded:
            self.reload_models()

        tensor = self.preprocess_image(image_input).to(self.device)
        model = self.best_model if self.best_model is not None else self.mobilenet_model

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        predicted_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        class_probabilities = {
            cls_name: round(float(probs[i]), 4)
            for i, cls_name in enumerate(self.classes)
        }

        return ModelPrediction(
            predicted_class=predicted_class,
            confidence=round(confidence, 4),
            class_probabilities=class_probabilities,
            architecture_used=self.architecture_name,
            model_version=self.MODEL_VERSION
        )

    def predict_with_comparison(
        self, image_input: Union[bytes, Image.Image, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Executes inference on both MobileNetV3-Large and EfficientNet-B0 architectures,
        returning dual-model predictions and consensus analysis.
        """
        if not self.mobilenet_loaded or not self.efficientnet_loaded:
            self.reload_models()

        tensor = self.preprocess_image(image_input).to(self.device)

        with torch.no_grad():
            m_logits = self.mobilenet_model(tensor)
            m_probs = torch.softmax(m_logits, dim=1).squeeze(0).cpu().numpy()

            e_logits = self.efficientnet_model(tensor)
            e_probs = torch.softmax(e_logits, dim=1).squeeze(0).cpu().numpy()

        m_idx = int(np.argmax(m_probs))
        e_idx = int(np.argmax(e_probs))

        m_class = self.classes[m_idx]
        e_class = self.classes[e_idx]

        m_conf = float(m_probs[m_idx])
        e_conf = float(e_probs[e_idx])

        consensus = (m_class == e_class)

        # Use the best model's architecture as primary
        if self.architecture_name == "EfficientNet-B0":
            primary_class = e_class
            primary_conf = e_conf
            primary_arch = "EfficientNet-B0"
            primary_probs = {cls: round(float(e_probs[i]), 4) for i, cls in enumerate(self.classes)}
            comp_class = m_class
            comp_conf = m_conf
            comp_arch = "MobileNetV3-Large"
            comp_probs = {cls: round(float(m_probs[i]), 4) for i, cls in enumerate(self.classes)}
        else:
            primary_class = m_class
            primary_conf = m_conf
            primary_arch = "MobileNetV3-Large"
            primary_probs = {cls: round(float(m_probs[i]), 4) for i, cls in enumerate(self.classes)}
            comp_class = e_class
            comp_conf = e_conf
            comp_arch = "EfficientNet-B0"
            comp_probs = {cls: round(float(e_probs[i]), 4) for i, cls in enumerate(self.classes)}

        return {
            "model_version": self.MODEL_VERSION,
            "primary_prediction": {
                "architecture": primary_arch,
                "predicted_class": primary_class,
                "confidence": round(primary_conf, 4),
                "probabilities": primary_probs,
                "weights_status": "trained_checkpoint" if self.best_model_loaded else "uninitialized"
            },
            "comparison_prediction": {
                "architecture": comp_arch,
                "predicted_class": comp_class,
                "confidence": round(comp_conf, 4),
                "probabilities": comp_probs,
                "weights_status": "trained_checkpoint" if (self.mobilenet_loaded if comp_arch == "MobileNetV3-Large" else self.efficientnet_loaded) else "uninitialized"
            },
            "consensus": {
                "agree": consensus,
                "consensus_class": primary_class if consensus else "Uncertain (Model Divergence)",
                "confidence_gap": round(abs(m_conf - e_conf), 4)
            }
        }

    def get_training_status(self) -> Dict[str, Any]:
        """
        Retrieves real-time training progress, training metrics, and model comparison data.
        """
        progress_path = os.path.join(MODELS_DIR, "training_progress.json")
        metrics_path = os.path.join(MODELS_DIR, "training_metrics.json")
        config_path = os.path.join(MODELS_DIR, "model_config.json")

        status_data: Dict[str, Any] = {
            "status": "idle",
            "dataset_image_count": 3829,
            "num_classes": len(self.classes),
            "class_names": self.classes,
            "current_model": self.architecture_name,
            "best_model_name": self.architecture_name if self.best_model_loaded else None
        }

        if os.path.exists(progress_path):
            try:
                with open(progress_path, "r") as f:
                    progress_data = json.load(f)
                    status_data.update(progress_data)
            except Exception as e:
                logger.warning(f"Failed to read training progress: {e}")

        if os.path.exists(metrics_path):
            try:
                with open(metrics_path, "r") as f:
                    metrics_data = json.load(f)
                    status_data["model_comparison"] = metrics_data.get("model_comparison", {})
                    status_data["best_model_metrics"] = metrics_data.get("best_model_metrics", {})
                    if "dataset_summary" in metrics_data:
                        status_data["dataset_summary"] = metrics_data["dataset_summary"]
            except Exception as e:
                logger.warning(f"Failed to read training metrics: {e}")

        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    config_data = json.load(f)
                    status_data["config"] = config_data
            except Exception as e:
                logger.warning(f"Failed to read model config: {e}")

        status_data["artifacts"] = {
            "confusion_matrix_url": "/api/training/artifacts/confusion_matrix.png",
            "training_history_url": "/api/training/artifacts/training_history.png",
            "confusion_matrix_exists": os.path.exists(os.path.join(MODELS_DIR, "confusion_matrix.png")),
            "training_history_exists": os.path.exists(os.path.join(MODELS_DIR, "training_history.png")),
            "best_model_exists": os.path.exists(os.path.join(MODELS_DIR, "best_model.pth"))
        }

        return status_data

    def check_health(self) -> str:
        best_state = "loaded" if self.best_model_loaded else "training/unloaded"
        return f"{self.MODEL_VERSION}: {self.architecture_name} [ready, {best_state}], classes={len(self.classes)}"


ml_service = MLService()
