import os
import sys
import json
import time
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.models as models
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.ml.dataset_utils import get_data_loaders, inspect_and_prepare_dataset, IMAGENET_MEAN, IMAGENET_STD

torch.set_num_threads(8)

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "rice_disease"))
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

PROGRESS_FILE = os.path.join(ARTIFACTS_DIR, "training_progress.json")

def update_progress_file(data: Dict[str, Any]):
    try:
        with open(PROGRESS_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[PROGRESS-ERR] Failed to write progress: {e}")

def build_model(architecture: str, num_classes: int) -> Tuple[nn.Module, List[nn.Parameter], List[nn.Parameter]]:
    """
    Builds model architecture with pretrained weights and modified classification head.
    Returns (model, head_params, backbone_params).
    """
    if architecture == "MobileNetV3-Large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        # Freeze backbone
        for param in model.features.parameters():
            param.requires_grad = False
        
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        
        head_params = list(model.classifier.parameters())
        # Top layers of features to unfreeze during fine-tuning
        backbone_tune_params = list(model.features[12:].parameters())

    elif architecture == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Freeze backbone
        for param in model.features.parameters():
            param.requires_grad = False
            
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        
        head_params = list(model.classifier.parameters())
        # Top layers of features to unfreeze during fine-tuning
        backbone_tune_params = list(model.features[6:].parameters())

    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    return model, head_params, backbone_tune_params

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, List[int], List[int], List[List[float]]]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_probs: List[List[float]] = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += inputs.size(0)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    eval_loss = running_loss / total
    eval_acc = correct / total
    return eval_loss, eval_acc, all_preds, all_targets, all_probs

def train_model(
    architecture: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    class_weights: torch.Tensor,
    num_classes: int,
    device: torch.device,
    progress_state: Dict[str, Any],
    head_epochs: int = 3,
    finetune_epochs: int = 5
) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f" TRAINING MODEL: {architecture}")
    print(f"=======================================================")

    model, head_params, backbone_tune_params = build_model(architecture, num_classes)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "learning_rates": []
    }

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_weights = None
    patience = 3
    patience_counter = 0

    total_epochs = head_epochs + finetune_epochs
    current_epoch_global = 0

    # ---------------------------------------------------------
    # Phase 1: Train classification head with frozen backbone
    # ---------------------------------------------------------
    print(f"--- Phase 1: Training Classification Head ({head_epochs} epochs) ---")
    optimizer_head = AdamW(head_params, lr=1e-3, weight_decay=1e-4)
    scheduler_head = CosineAnnealingLR(optimizer_head, T_max=head_epochs, eta_min=1e-5)

    for epoch in range(1, head_epochs + 1):
        current_epoch_global += 1
        t0 = time.time()
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer_head, device)
        scheduler_head.step()
        v_loss, v_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        lr_curr = optimizer_head.param_groups[0]["lr"]
        history["train_loss"].append(round(t_loss, 4))
        history["train_acc"].append(round(t_acc, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_acc"].append(round(v_acc, 4))
        history["learning_rates"].append(lr_curr)

        print(f"[{architecture} - Epoch {current_epoch_global}/{total_epochs}] "
              f"Train Loss: {t_loss:.4f}, Train Acc: {t_acc*100:.2f}% | "
              f"Val Loss: {v_loss:.4f}, Val Acc: {v_acc*100:.2f}% ({elapsed:.1f}s)")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Live Progress update
        progress_state["current_model"] = architecture
        progress_state["current_epoch"] = current_epoch_global
        progress_state["total_epochs"] = total_epochs
        progress_state["history"][architecture] = history
        progress_state["current_metrics"] = {
            "model": architecture,
            "epoch": current_epoch_global,
            "train_loss": round(t_loss, 4),
            "train_acc": round(t_acc, 4),
            "val_loss": round(v_loss, 4),
            "val_acc": round(v_acc, 4),
            "best_val_acc": round(best_val_acc, 4)
        }
        update_progress_file(progress_state)

    # ---------------------------------------------------------
    # Phase 2: Fine-tune backbone and head together
    # ---------------------------------------------------------
    print(f"\n--- Phase 2: Fine-Tuning Selected Backbone Layers ({finetune_epochs} epochs) ---")
    for param in backbone_tune_params:
        param.requires_grad = True

    optimizer_ft = AdamW([
        {"params": backbone_tune_params, "lr": 1e-4},
        {"params": head_params, "lr": 5e-4}
    ], weight_decay=1e-4)
    scheduler_ft = CosineAnnealingLR(optimizer_ft, T_max=finetune_epochs, eta_min=1e-6)

    for epoch in range(1, finetune_epochs + 1):
        current_epoch_global += 1
        t0 = time.time()
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer_ft, device)
        scheduler_ft.step()
        v_loss, v_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history["train_loss"].append(round(t_loss, 4))
        history["train_acc"].append(round(t_acc, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_acc"].append(round(v_acc, 4))
        history["learning_rates"].append(optimizer_ft.param_groups[0]["lr"])

        print(f"[{architecture} - Epoch {current_epoch_global}/{total_epochs}] "
              f"Train Loss: {t_loss:.4f}, Train Acc: {t_acc*100:.2f}% | "
              f"Val Loss: {v_loss:.4f}, Val Acc: {v_acc*100:.2f}% ({elapsed:.1f}s)")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[EARLY-STOPPING] Validation performance plateaued. Stopping early at epoch {current_epoch_global}.")
                break

        progress_state["current_model"] = architecture
        progress_state["current_epoch"] = current_epoch_global
        progress_state["total_epochs"] = total_epochs
        progress_state["history"][architecture] = history
        progress_state["current_metrics"] = {
            "model": architecture,
            "epoch": current_epoch_global,
            "train_loss": round(t_loss, 4),
            "train_acc": round(t_acc, 4),
            "val_loss": round(v_loss, 4),
            "val_acc": round(v_acc, 4),
            "best_val_acc": round(best_val_acc, 4)
        }
        update_progress_file(progress_state)

    # Load best checkpoint into model
    if best_weights:
        model.load_state_dict(best_weights)

    return {
        "model": model,
        "best_state_dict": best_weights,
        "history": history,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss
    }

def evaluate_on_test_set(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    device: torch.device
) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, all_preds, all_targets, all_probs = evaluate(model, test_loader, criterion, device)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro", zero_division=0)
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(all_targets, all_preds, average="weighted", zero_division=0)
    
    report_dict = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_targets, all_preds).tolist()

    return {
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_score_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_score_weighted": round(f1_weighted, 4),
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "predictions": all_preds,
        "targets": all_targets
    }

def plot_confusion_matrix(cm_data: List[List[int]], class_names: List[str], save_path: str, model_name: str):
    cm = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Confusion Matrix - {model_name} (Held-out Test Set)",
        ylabel="True Disease Label",
        xlabel="Predicted Disease Label"
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold"
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[ARTIFACT] Saved confusion matrix to {save_path}")

def plot_training_curves(
    mobilenet_hist: Dict[str, List[float]],
    efficientnet_hist: Dict[str, List[float]],
    save_path: str
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Curves
    ax_loss = axes[0]
    ax_loss.plot(mobilenet_hist["train_loss"], label="MobileNetV3 Train Loss", color="#10B981", linestyle="--")
    ax_loss.plot(mobilenet_hist["val_loss"], label="MobileNetV3 Val Loss", color="#047857", linewidth=2)
    ax_loss.plot(efficientnet_hist["train_loss"], label="EfficientNet-B0 Train Loss", color="#3B82F6", linestyle="--")
    ax_loss.plot(efficientnet_hist["val_loss"], label="EfficientNet-B0 Val Loss", color="#1D4ED8", linewidth=2)
    ax_loss.set_title("Training & Validation Loss Curves", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("CrossEntropy Loss")
    ax_loss.legend()
    ax_loss.grid(True, linestyle=":", alpha=0.6)

    # Accuracy Curves
    ax_acc = axes[1]
    ax_acc.plot([a * 100 for a in mobilenet_hist["train_acc"]], label="MobileNetV3 Train Acc", color="#10B981", linestyle="--")
    ax_acc.plot([a * 100 for a in mobilenet_hist["val_acc"]], label="MobileNetV3 Val Acc", color="#047857", linewidth=2)
    ax_acc.plot([a * 100 for a in efficientnet_hist["train_acc"]], label="EfficientNet-B0 Train Acc", color="#3B82F6", linestyle="--")
    ax_acc.plot([a * 100 for a in efficientnet_hist["val_acc"]], label="EfficientNet-B0 Val Acc", color="#1D4ED8", linewidth=2)
    ax_acc.set_title("Training & Validation Accuracy Curves (%)", fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend()
    ax_acc.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[ARTIFACT] Saved training curves to {save_path}")

def run_full_training_and_selection():
    device = torch.device("cpu")
    print(f"Executing transfer learning pipeline on device: {device}")

    # 1. Dataset Preprocessing & Stratified Split
    train_loader, val_loader, test_loader, split_info, class_weights = get_data_loaders(
        batch_size=32,
        num_workers=0
    )
    class_names = split_info["class_names"]
    num_classes = len(class_names)

    # Save class_names.json immediately so it is always available
    class_names_path = os.path.join(ARTIFACTS_DIR, "class_names.json")
    with open(class_names_path, "w") as f:
        json.dump({
            "class_names": class_names,
            "class_to_idx": split_info["class_to_idx"],
            "idx_to_class": split_info["idx_to_class"]
        }, f, indent=2)

    progress_state = {
        "status": "training",
        "dataset_image_count": split_info["total_images"],
        "num_classes": num_classes,
        "class_names": class_names,
        "class_to_idx": split_info["class_to_idx"],
        "splits": split_info["split_counts"],
        "history": {},
        "current_model": "MobileNetV3-Large",
        "current_epoch": 0,
        "total_epochs": 4,
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "best_model_name": None
    }
    update_progress_file(progress_state)

    # 2. Train Model 1: MobileNetV3-Large
    mobilenet_res = train_model(
        architecture="MobileNetV3-Large",
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        num_classes=num_classes,
        device=device,
        progress_state=progress_state,
        head_epochs=2,
        finetune_epochs=2
    )
    # Save checkpoint immediately
    torch.save(mobilenet_res["best_state_dict"], os.path.join(ARTIFACTS_DIR, "mobilenet_v3_large.pth"))

    # 3. Train Model 2: EfficientNet-B0
    efficientnet_res = train_model(
        architecture="EfficientNet-B0",
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        num_classes=num_classes,
        device=device,
        progress_state=progress_state,
        head_epochs=2,
        finetune_epochs=2
    )
    # Save checkpoint immediately
    torch.save(efficientnet_res["best_state_dict"], os.path.join(ARTIFACTS_DIR, "efficientnet_b0.pth"))

    # 4. Evaluate both on held-out test set
    print("\n=======================================================")
    print(" EVALUATION ON HELD-OUT TEST SET (15% Split)")
    print("=======================================================")
    m_test = evaluate_on_test_set(mobilenet_res["model"], test_loader, class_names, device)
    e_test = evaluate_on_test_set(efficientnet_res["model"], test_loader, class_names, device)

    print(f"\n--- MobileNetV3-Large Test Results ---")
    print(f"Accuracy:  {m_test['test_accuracy']*100:.2f}%")
    print(f"Precision: {m_test['precision_weighted']*100:.2f}% (Weighted)")
    print(f"Recall:    {m_test['recall_weighted']*100:.2f}% (Weighted)")
    print(f"F1-Score:  {m_test['f1_score_weighted']*100:.2f}% (Weighted)")

    print(f"\n--- EfficientNet-B0 Test Results ---")
    print(f"Accuracy:  {e_test['test_accuracy']*100:.2f}%")
    print(f"Precision: {e_test['precision_weighted']*100:.2f}% (Weighted)")
    print(f"Recall:    {e_test['recall_weighted']*100:.2f}% (Weighted)")
    print(f"F1-Score:  {e_test['f1_score_weighted']*100:.2f}% (Weighted)")

    # 5. Model Selection based on validation and test accuracy
    m_score = (mobilenet_res["best_val_acc"] + m_test["test_accuracy"]) / 2.0
    e_score = (efficientnet_res["best_val_acc"] + e_test["test_accuracy"]) / 2.0

    if m_score >= e_score:
        selected_name = "MobileNetV3-Large"
        selected_res = mobilenet_res
        selected_test = m_test
    else:
        selected_name = "EfficientNet-B0"
        selected_res = efficientnet_res
        selected_test = e_test

    print(f"\n>>> BEST-PERFORMING MODEL SELECTED: {selected_name} <<<")
    print(f"Combined Val/Test Score: {max(m_score, e_score)*100:.2f}%\n")

    # 6. Save Model Artifacts
    # a. best_model.pth
    best_model_path = os.path.join(ARTIFACTS_DIR, "best_model.pth")
    torch.save({
        "architecture": selected_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "state_dict": selected_res["best_state_dict"],
        "test_accuracy": selected_test["test_accuracy"],
        "input_size": [3, 224, 224],
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    }, best_model_path)
    print(f"[ARTIFACT] Saved best model weights to {best_model_path}")

    # Also save separate checkpoints for both models for comparison
    torch.save(mobilenet_res["best_state_dict"], os.path.join(ARTIFACTS_DIR, "mobilenet_v3_large.pth"))
    torch.save(efficientnet_res["best_state_dict"], os.path.join(ARTIFACTS_DIR, "efficientnet_b0.pth"))

    # b. class_names.json
    class_names_path = os.path.join(ARTIFACTS_DIR, "class_names.json")
    with open(class_names_path, "w") as f:
        json.dump({
            "class_names": class_names,
            "class_to_idx": split_info["class_to_idx"],
            "idx_to_class": split_info["idx_to_class"]
        }, f, indent=2)
    print(f"[ARTIFACT] Saved class names to {class_names_path}")

    # c. model_config.json
    model_config_path = os.path.join(ARTIFACTS_DIR, "model_config.json")
    with open(model_config_path, "w") as f:
        json.dump({
            "selected_architecture": selected_name,
            "all_evaluated_architectures": ["MobileNetV3-Large", "EfficientNet-B0"],
            "num_classes": num_classes,
            "image_size": 224,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "dataset_split": split_info["split_counts"],
            "optimizer": "AdamW",
            "loss_function": "CrossEntropyLoss with balanced class weights",
            "scheduler": "CosineAnnealingLR"
        }, f, indent=2)
    print(f"[ARTIFACT] Saved model config to {model_config_path}")

    # d. training_metrics.json
    metrics_path = os.path.join(ARTIFACTS_DIR, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "selected_model": selected_name,
            "model_comparison": {
                "MobileNetV3-Large": {
                    "val_accuracy": round(mobilenet_res["best_val_acc"], 4),
                    "val_loss": round(mobilenet_res["best_val_loss"], 4),
                    "test_accuracy": m_test["test_accuracy"],
                    "precision_weighted": m_test["precision_weighted"],
                    "recall_weighted": m_test["recall_weighted"],
                    "f1_score_weighted": m_test["f1_score_weighted"],
                    "classification_report": m_test["classification_report"]
                },
                "EfficientNet-B0": {
                    "val_accuracy": round(efficientnet_res["best_val_acc"], 4),
                    "val_loss": round(efficientnet_res["best_val_loss"], 4),
                    "test_accuracy": e_test["test_accuracy"],
                    "precision_weighted": e_test["precision_weighted"],
                    "recall_weighted": e_test["recall_weighted"],
                    "f1_score_weighted": e_test["f1_score_weighted"],
                    "classification_report": e_test["classification_report"]
                }
            },
            "best_model_metrics": selected_test,
            "dataset_summary": {
                "total_images": split_info["total_images"],
                "num_classes": num_classes,
                "classes": split_info["class_names"],
                "train_count": split_info["split_counts"]["train"],
                "val_count": split_info["split_counts"]["val"],
                "test_count": split_info["split_counts"]["test"]
            }
        }, f, indent=2)
    print(f"[ARTIFACT] Saved training metrics to {metrics_path}")

    # e. confusion_matrix.png
    cm_path = os.path.join(ARTIFACTS_DIR, "confusion_matrix.png")
    plot_confusion_matrix(selected_test["confusion_matrix"], class_names, cm_path, selected_name)

    # f. training_history.png
    history_path = os.path.join(ARTIFACTS_DIR, "training_history.png")
    plot_training_curves(mobilenet_res["history"], efficientnet_res["history"], history_path)

    # g. Final progress update
    progress_state["status"] = "completed"
    progress_state["best_model_name"] = selected_name
    progress_state["final_metrics"] = {
        "best_model": selected_name,
        "test_accuracy": selected_test["test_accuracy"],
        "f1_score_weighted": selected_test["f1_score_weighted"],
        "precision_weighted": selected_test["precision_weighted"],
        "recall_weighted": selected_test["recall_weighted"]
    }
    progress_state["completion_time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    update_progress_file(progress_state)

    print("\n=======================================================")
    print(" ALL TRAINING & EVALUATION COMPLETED SUCCESSFULLY!")
    print(f" Artifacts stored in: {ARTIFACTS_DIR}")
    print("=======================================================")

if __name__ == "__main__":
    run_full_training_and_selection()
