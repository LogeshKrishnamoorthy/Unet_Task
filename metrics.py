import torch
from torchmetrics import Accuracy, Precision, Recall, F1Score, JaccardIndex
from torchmetrics.segmentation import DiceScore

# acc = Accuracy(task="binary")
# prec = Precision(task="binary")
# rec = Recall(task="binary")
# f1 = F1Score(task="binary")
# iou = JaccardIndex(task="binary")
# dice = DiceScore(num_classes=2)

def binary_accuracy( y_pred, y_true):
    """
    “All images vote equally”
    y_true: [B,1,H,W] float (0 or 1)
    y_pred: [B,1,H,W] logits
    """
    y_pred_labels = (y_pred > 0.5).float()
    acc = (y_pred_labels == y_true).float().mean(dim=(1,2,3))
    return acc

def dice_score(y_pred, y_true, smooth=1e-6):
    y_pred = (y_pred > 0.5).float()
    intersection = (y_pred * y_true).sum(dim=(1,2,3))  # per image
    union = y_pred.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice

def iou_score(y_pred, y_true, smooth=1e-6):
    y_pred = (y_pred > 0.5).float()
    # Per-image intersection
    intersection = (y_pred * y_true).sum(dim=(1,2,3))
    # Per-image union
    union = y_pred.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3)) - intersection   # union = pred + true - overlap
    iou = (intersection + smooth) / (union + smooth)
    return iou

def precision_recall(y_pred,y_true):
    # Flatten masks to simplify computation
    y_pred_flat = y_pred.view(-1)
    y_true_flat = y_true.view(-1)
    # True positives, false positives, false negatives
    TP = ((y_pred_flat == 1) & (y_true_flat == 1)).sum().item()
    FP = ((y_pred_flat == 1) & (y_true_flat == 0)).sum().item()
    FN = ((y_pred_flat == 0) & (y_true_flat == 1)).sum().item()
    # Precision and recall
    # precision = TP / (TP + FP) if (TP + FP) != 0 else 0.0
    # recall = TP / (TP + FN) if (TP + FN) != 0 else 0.0
    return TP, FP, FN