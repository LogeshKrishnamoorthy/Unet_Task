import os
import datetime
from timeit import default_timer as timer  #  end - start
import torch
from torch import nn
from typing import Callable, Union  # aviod pylance error
from typing import cast,Sized
from model_unet import UNet
from dataset import create_dataloaders
from metrics import binary_accuracy,dice_score,iou_score,precision_recall
from plotting import plot_batch_images_masks_preds
from tqdm import tqdm
from checkpoints import save_checkpoint,load_checkpoint
from utilities import print_train_time


image_dir=r"/home/logesh-inc5718/Zoho/Tasks/Task4_UNet_Semantic_Segmentation/Pytorch-UNet/data/train"
mask_dir=r"/home/logesh-inc5718/Zoho/Tasks/Task4_UNet_Semantic_Segmentation/Pytorch-UNet/data/train_masks"
batch_size = 4
num_workers = 6

train_loader,val_loader, test_loader = create_dataloaders(image_dir,mask_dir,batch_size,num_workers)

# images, masks = next(iter(train_loader))
# print(images.shape)
# print(masks.shape)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = "cuda" if torch.cuda.is_available() else "cpu"

# It will only activate when CUDA is available.
if device == "cuda":
    torch.backends.cudnn.benchmark = True  # Enable cuDNN Optimization to accelerates convolution-heavy models like U-Net.

model_unet = UNet(in_channels=3,out_channels=1).to(device=device)

log_file = os.path.join(os.getcwd(), "Metrics_Log_Train_Test.txt")

# loss_fn = nn.BCEWithLogitsLoss()

class DiceLoss(nn.Module):     # Dice_Loss=1−Dice Score
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)  # convert logits → probabilities
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (probs.sum(dim=1) + targets.sum(dim=1) + self.smooth)
        return 1 - dice.mean()
    
bce_loss = nn.BCEWithLogitsLoss()
dice_loss = DiceLoss()
def combined_loss(preds, targets):
    bce = bce_loss(preds, targets)
    dice = dice_loss(preds, targets)
    return 0.5*bce + 0.5*dice  # Sometimes Dice dominates training, so we balance it:
loss_fn = combined_loss         # BCE  -> "Classify pixels correctly", Dice -> "Make the whole object shape correct"

optimizer = torch.optim.Adam(params=model_unet.parameters(), 
                            lr=0.001)


def train_step(epoch,
               model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
            #  loss_fn: torch.nn.Module,  # Expected → nn.Module , Got → FunctionType is not assignable to Module  (error from pylance)
               loss_fn: Union[torch.nn.Module, Callable],
               optimizer: torch.optim.Optimizer,
               binary_accuracy,
               plot_first_batch,  
               device: torch.device = device):
    model.train()
    train_loss, train_acc,train_dice,train_iou,total_samples = 0, 0,0,0,0
    # For precision/recall
    TP_total, FP_total, FN_total = 0, 0, 0

    model.to(device)
    for  batch_idx, (X, y) in enumerate(tqdm(data_loader, total=len(data_loader), desc=f"Epoch {epoch}")):

        # 1. Send data to GPU
        X, y = X.to(device,non_blocking=True), y.to(device,non_blocking=True)

        batch_size = X.size(0)
        total_samples += batch_size

        # 2. Zero gradients
        optimizer.zero_grad()

        # 3. Forward pass (logits)
        y_pred = model(X)     # pred == mask both are [B,1,H,W]

        # 4. Compute loss (logits expected for BCEWithLogits)
        loss = loss_fn(y_pred, y)    # sigmoid is only apply for loss function not all becuase loss are BCE + sigmoid

        # 5. Backward pass
        loss.backward()

        # 6. Optimizer step
        optimizer.step()

        # y = y.float()  # convert to float
        # y = F.interpolate(y, size=y_pred.shape[2:], mode='nearest')  # resize mask, Bilinear interpolation creates fractional values like: 0.34, 0.78, 0.12

        # 7. Convert logits → probabilities
        y_pred = torch.sigmoid(y_pred)

        # 8. Threshold for metrics
        y_pred_thresh = (y_pred > 0.5).float()  # for plotting & metrics and precision recall


        
        # ---------------- Metrics ----------------
        # loss (per-batch average loss) → (scaled loss proportional to batch size)
        train_loss += loss.item() * batch_size

        # accuracy --> Accuracy always counts pixels with sum() for both binary and multiclass
        # Sum of per-image accuracies in the batch
        train_acc += binary_accuracy(y_pred, y).sum().item()  # but here y_pred has not a sigmoid we add sigmoid manually
        
        # Dice Score
        train_dice += dice_score(y_pred,y).sum().item()  # .sum() counts how many foreground pixels belong to each set.

        # Iou score
        train_iou += iou_score(y_pred,y).sum().item()

        # Precision and recall
        TP, FP, FN = precision_recall(y_pred_thresh, y)
        # Accumulate TP, FP, FN for epoch-level precision/recall
        TP_total += TP
        FP_total += FP
        FN_total += FN

        # ---------------- Plot batches ----------------
        plot_batch_images_masks_preds(X[0:1], y[0:1], y_pred_thresh[0:1],check = "Training", save_path=f"Current_Training_Batch_Samples.png",max_samples=1, loss=train_loss/total_samples,iou=train_iou/total_samples)

        plot_intial_final_during_training = ["Intial","Final"]
        for i in range(len(plot_intial_final_during_training)):
            if ((i==0 and batch_idx == 0) or (i==1 and batch_idx == int(len(data_loader))-2)) and plot_first_batch:
                plot_batch_images_masks_preds(X, y, y_pred_thresh,check = "Training",save_path=f"Epoch_{epoch}_Training_{plot_intial_final_during_training[i]}_Batch_Samples.png",max_samples=None, loss=train_loss/total_samples,iou=train_iou/total_samples)

        # ---------------- Logging ----------------
        if batch_idx % 25 == 0:
            # Running averages so far
            current_loss = train_loss / total_samples
            current_acc = train_acc / total_samples
            current_dice = train_dice / total_samples
            current_iou = train_iou / total_samples

            current_precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) != 0 else 0.0
            current_recall = TP_total / (TP_total + FN_total) if (TP_total + FN_total) != 0 else 0.0

            current_lr = optimizer.param_groups[0]['lr']

            if batch_idx == 0:
                log_text = f"===== Epoch {epoch} =====\nTraining Log Metrics:\n"
            else:
                log_text = ""

            log_text  += (
                f"{datetime.datetime.now().strftime('%d-%m-%Y %H:%M:%S')} | "
                f"Batch {batch_idx+1}/{len(data_loader)} | "
                f"Processed {total_samples}/{len(cast(Sized, data_loader.dataset))} samples | "
                f"LR: {current_lr:.6f} | "
                f"Loss: {current_loss:.5f} | "
                f"Acc: {current_acc*100:.2f}% | "
                f"Dice: {current_dice:.4f} | "
                f"IoU: {current_iou:.4f} | "
                f"Prec: {current_precision:.4f} | "
                f"Rec: {current_recall:.4f}\n"
            )
            print(log_text)
            
            mode = "w" if (batch_idx == 0 and epoch == 1)  else "a"
            with open(log_file, mode) as f:
                f.write(log_text  + "\n")

    # Calculate loss and accuracy per epoch and print out what's happening
    train_loss /= total_samples
    train_acc /= total_samples
    train_dice /= total_samples
    train_iou /= total_samples
    train_precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) != 0 else 0.0
    train_recall = TP_total / (TP_total + FN_total) if (TP_total + FN_total) != 0 else 0.0

    epoch_log = (f"\n\n\nOverall Training Metrics: \n" 
                 f"Train loss: {train_loss:.5f} | Train accuracy: {train_acc*100:.4f}% | Train Dice Score: {train_dice:.4f} | Train IoU Score: {train_iou:.4f} | Train Precision: {train_precision:.4f} | Train Recall: {train_recall:.4f}\n")
    print(epoch_log)

    with open(log_file, "a") as f:
        f.write(epoch_log + "\n")

    return train_loss, train_iou

def test_step(data_loader: torch.utils.data.DataLoader,
              model: torch.nn.Module,
            # loss_fn: torch.nn.Module,  # Expected → nn.Module , Got → FunctionType is not assignable to Module  (error from pylance)
              loss_fn: Union[torch.nn.Module, Callable],
              plot_first_batch,
              binary_accuracy,
              check,
              device: torch.device = device):
    test_loss, test_acc,test_iou,total_samples = 0, 0,0,0
    # For precision/recall
    TP_total, FP_total, FN_total = 0, 0, 0
    model.to(device)
    model.eval() # put model in eval mode
    # Turn on inference context manager
    with torch.inference_mode(): 
        for batch_idx,(X, y) in enumerate(tqdm(data_loader, total=len(data_loader), desc=check, leave=False)):
            # Send data to GPU
            X, y = X.to(device,non_blocking=True), y.to(device,non_blocking=True)
            
            # 1. Forward pass
            test_pred = model(X)

            # y = y.float()
            # y = F.interpolate(y, size=test_pred.shape[2:], mode='nearest')

            '''If you resize mask using default interpolation (bilinear),   
            it will create float values (0.3, 0.7, etc.) and destroy class labels.'''
            
            # 2. Calculate loss and accuracy
            loss = loss_fn(test_pred, y)

            test_pred = torch.sigmoid(test_pred)

            batch_size = X.size(0)
            total_samples += batch_size
            
            test_loss += loss.item() * batch_size
            test_acc += binary_accuracy(test_pred,y).sum().item()
            test_iou += iou_score(test_pred,y).sum().item()

            test_pred_thresh = (test_pred > 0.5).float() 
            TP, FP, FN  = precision_recall(test_pred_thresh, y)
            # Accumulate TP, FP, FN for epoch-level precision/recall
            TP_total += TP
            FP_total += FP
            FN_total += FN

            plot_batch_images_masks_preds(X[0:1], y[0:1], test_pred_thresh[0:1],check=f"{check}",save_path=f"Current_{check}_Batch_Samples.png",max_samples=1, loss=test_loss/total_samples,iou=test_iou/total_samples)
            if (batch_idx == 0) and plot_first_batch:
                plot_batch_images_masks_preds(X, y, test_pred_thresh,check=f"{check}",save_path=f"{check}_Image_Mask_Pred_Samples.png",max_samples=None,loss=test_loss/total_samples,iou=test_iou/total_samples)
                

            if batch_idx % 25 == 0:
                if batch_idx == 0:
                    log_text = f"{check} Log Metrics:\n"
                else:
                    log_text = ""

                log_text += (
                    f"{datetime.datetime.now().strftime('%d-%m-%Y %H:%M:%S')} | "
                    f"Batch {batch_idx+1}/{len(data_loader)} | "
                    f"Processed {total_samples}/{len(cast(Sized, data_loader.dataset))} samples | "
                    f"Loss: {(test_loss/total_samples):.5f} | "
                    f"Acc: {(test_acc/total_samples)*100:.2f}% | "
                    f"IoU: {(test_iou/total_samples):.4f} | "
                    f"Prec: {(TP_total/(TP_total+FP_total) if (TP_total+FP_total)!=0 else 0.0):.4f} | "
                    f"Rec: {(TP_total/(TP_total+FN_total) if (TP_total+FN_total)!=0 else 0.0):.4f}\n"
                )

                print(log_text)

                with open(log_file, "a") as f:
                    f.write(log_text + "\n")


    # After loop → overall test metrics
    test_loss /= total_samples
    test_acc /= total_samples
    test_iou /= total_samples
    test_precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) != 0 else 0.0
    test_recall = TP_total / (TP_total + FN_total) if (TP_total + FN_total) != 0 else 0.0

    test_epoch_log = (
        f"\n\n\nOverall {check} Metrics: \n"
        f"Test loss: {test_loss:.5f} | "
        f"Test accuracy: {test_acc*100:.2f}% | "
        f"Test IoU score: {test_iou:.4f} | "
        f"Test Precision: {test_precision:.4f} | "
        f"Test Recall: {test_recall:.4f}\n"
    )

    print( test_epoch_log)

    with open(log_file, "a") as f:
        f.write(test_epoch_log + "\n")

    return test_loss, test_iou




if __name__ == "__main__":
    torch.manual_seed(42)

    x_batch, y_batch = next(iter(train_loader))
    print("Image shape:", x_batch.shape)
    print("Mask shape:", y_batch.shape)

    # ==============================
    # Checkpoint Directory
    # ==============================

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    latest_checkpoint = os.path.join(checkpoint_dir, "latest_checkpoint.pth")  # latest_checkpoint exists only as a string, not a real file.

    best_iou = 0
    start_epoch = 1

    # ==============================
    # Resume Training (if checkpoint exists)
    # ==============================

    if os.path.exists(latest_checkpoint):

        start_epoch, _ = load_checkpoint(   # optimizer and model weights are still restored from the checkpoint,so training will continue exactly as it left off.
            latest_checkpoint,
            model_unet,
            optimizer
        )

        start_epoch += 1
        print(f"Resuming training from epoch {start_epoch}")

    # ==============================
    # Training Timer
    # ==============================

    train_time_start_on_gpu = timer()

    epochs = 5

    # ==============================
    # Training Loop
    # ==============================
    overall_train_loss, overall_train_iou = 0.0, 0.0
    overall_val_loss, overall_val_iou = 0.0, 0.0

    for epoch in tqdm(range(start_epoch, epochs+1)):

        print(f"Epoch: {epoch}\n---------")

        train_loss, train_iou = train_step(
            epoch=epoch,
            data_loader=train_loader,
            model=model_unet,
            loss_fn=loss_fn,
            optimizer=optimizer,
            plot_first_batch=True,
            binary_accuracy=binary_accuracy
        )

        # ==============================
        # Validation
        # ==============================
        val_loss,val_iou = test_step(
        data_loader=val_loader,
        model=model_unet,
        loss_fn=loss_fn,
        plot_first_batch=True,
        check="Validating",
        binary_accuracy=binary_accuracy
        )

        overall_train_loss = train_loss
        overall_train_iou = train_iou
        overall_val_loss = val_loss
        overall_val_iou = val_iou

        # ==============================
        # Save Latest Checkpoint (for resume)
        # ==============================

        save_checkpoint(
            epoch,
            model_unet,
            optimizer,
            train_loss,
            latest_checkpoint
        )

        # ==============================
        # Save Best Model
        # ==============================
        if val_iou > best_iou:
            best_iou = val_iou

            best_model_path = os.path.join(
                checkpoint_dir,
                "best_unet_model.pth"
            )

            torch.save(model_unet.state_dict(), best_model_path)

            print(f"Best model updated (IoU: {best_iou:.4f})")

        # ==============================
        # Parent directory checkpoint
        # ==============================
        parent_dir = os.getcwd()
        
        # Remove old parent checkpoint
        for file in os.listdir(parent_dir):
            if file.startswith("latest_checkpoint_epoch_") and file.endswith(".pth"):
                os.remove(os.path.join(parent_dir, file))
        
        # Save new checkpoint with current epoch
        parent_checkpoint = os.path.join(
            parent_dir,
            f"latest_checkpoint_epoch_{epoch}.pth"
        )
        
        save_checkpoint(
            epoch,
            model_unet,
            optimizer,
            train_loss,
            parent_checkpoint
        )

        # ==============================
        # Save Epoch Checkpoint
        # ==============================

        epoch_checkpoint = os.path.join(
            checkpoint_dir,
            f"unet_epoch_{epoch}.pth"
        )

        save_checkpoint(
            epoch,
            model_unet,
            optimizer,
            train_loss,
            epoch_checkpoint
        )

        # ==================================
        # If last epoch finished
        # ==================================
        if epoch == epochs:
            keep_file = "best_unet_model.pth"
            for item in os.listdir(checkpoint_dir):
                item_path = os.path.join(checkpoint_dir, item)
                if item == keep_file:
                    continue   # keep best model
                if os.path.isfile(item_path):
                    os.remove(item_path)
            print("Training completed. All checkpoints removed except best model.")

    # ==============================
    # Training End Time
    # ==============================

    train_time_end_on_gpu = timer()


    # ==============================
    # Testing
    # ==============================
    best_model_path = os.path.join(checkpoint_dir, "best_unet_model.pth")
    if os.path.exists(best_model_path):
        model_unet.load_state_dict(torch.load(best_model_path,map_location=device))
        print("Loaded best model for testing")
    else:
        print("Best model not found, using last model")

    model_unet.eval()
    overall_test_loss, overall_test_iou = test_step(
        data_loader=test_loader,
        model=model_unet,
        loss_fn=loss_fn,
        plot_first_batch=True,
        check="Testing",
        binary_accuracy=binary_accuracy
    )

    log = (
        f"\n\n\nOverall Train/Val/Test loss and Iou: \n"
        f"Train loss: {overall_train_loss:.5f} | "
        f"Train IoU score: {overall_train_iou:.4f} | "
        f"Validation loss: {overall_val_loss:.5f} | "
        f"Validation IoU score: {overall_val_iou:.4f} | "
        f"Test loss: {overall_test_loss:.5f} | "
        f"Test IoU score: {overall_test_iou:.4f} "
    )

    print(log)

    total_train_time_sec, total_train_time = print_train_time(start=train_time_start_on_gpu,
                                                end=train_time_end_on_gpu,
                                                device=device)

    with open(log_file, "a") as f:
        f.write(log + "\n" + total_train_time  + "\n")

