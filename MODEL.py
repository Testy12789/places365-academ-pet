import torch
import torch.nn as nn
from yaml import safe_load
from sklearn.metrics import f1_score, precision_score, recall_score
import os
from tqdm import tqdm

with open("config.yaml", "r") as f:
    config = safe_load(f)

class Model(nn.Module):

    def __init__(self, model, optimizer, scheduler, t_ld, v_ld, criterion, scaler, stage):
        super().__init__()

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.scaler = scaler

        self.t_ld = t_ld
        self.v_ld = v_ld

        self.stage = stage

        self.epoch = 0
        self.no_improve = 0
        self.best = 0
        self.STOP = False

        for key, value in config.items():
            
            setattr(self, key, value)


    # ======================= TRAIN / VALIDATION ===============================
    def train_epoch(self):
        """ 1 pass with CutMix"""
        self.model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(self.t_ld, desc= f"Epoch[{self.epoch+1}/{self.EPOCHS}]", ascii= "-#", ncols= 120):
            imgs, labels = imgs.to(self.DEVICE), labels.to(self.DEVICE)
            
            # Add a augumentation per epoch
            imgs, labels = cutmix_mixup(imgs, labels)
        
            self.optimizer.zero_grad()
            with torch.amp.autocast(self.DEVICE):
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)

            # 🔹 scale → backward → step
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
   

            running_loss += loss.item()
        
        train_loss = running_loss / len(self.t_ld)
        return train_loss

    def validate(self):
            """ Validation """
            self.model.eval()
            corect, total, running_loss = 0.0, 0.0, 0.0
            all_labels, all_preds = [], []
            with torch.no_grad():
                for imgs, labels in tqdm(self.v_ld, desc= "validation", ascii= "-#", ncols= 120):
                    imgs, labels = imgs.to(self.DEVICE), labels.to(self.DEVICE)

                    outputs = self.model(imgs)
                    loss = self.criterion(outputs, labels)

                    running_loss += loss.item()
                    
                    # Catch all results
                    preds = torch.argmax(outputs, dim= 1)
                    corect += (preds == labels).sum().item()
                    total += labels.size(0)
                    
                    # move on cpu for metrics
                    all_labels.extend(labels.cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())
                
                # Calculate metrics
                val_loss = running_loss / len(self.v_ld)
                acc = corect / total
                recal = recall_score(all_labels, all_preds, average= "weighted")
                f1 = f1_score(all_labels, all_preds, average= "weighted")
                prec = precision_score(all_labels, all_preds, average= "weighted", zero_division= 0)
            
                return val_loss, acc, recal, f1, prec

    # ============= EARLY STOP ==================== 
    def stop(self, target):
        """ Early stop with checkpoint """

        if target > self.best + self.MIN_DELTA:
            self.best = target
            self.no_improve = 0
            if self.SAVE_WEIGHTS:
                # Save features of epoch for load them to continue

                os.makedirs("models", exist_ok=True)
                torch.save({
                    "model":     self.model.state_dict(),
                    "optim":     self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "epoch":     self.epoch + 1, # + 1 bс its python cycle
                    "stage":     self.stage,
                    "best":      self.best,
                }, "models/best.pth")
        else:
            self.no_improve += 1
            if self.no_improve == self.PATIENCE:
                self.STOP = True

        if self.SAVE_WEIGHTS:
                    os.makedirs("models", exist_ok=True)
                    torch.save({
                        "model":     self.model.state_dict(),
                        "optim":     self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "epoch":     self.epoch + 1,
                        "stage":     self.stage,
                        "best":      self.best,
                    }, "models/last.pth")
        return
    def train_stage(self):
        """ 1 stage pass """
        for epoch in range(self.epoch, self.EPOCHS//2):
                self.epoch = epoch
            
                train_loss = self.train_epoch()
                self.scheduler.step()
                val_loss, acc, recall, f1, prec = self.validate()
            
                metrics = {
                    "train_loss": float(f"{train_loss:.4f}"),
                    "val_loss": float(f"{val_loss:.4f}"),
                    "acc": float(f"{acc:.4f}"),
                    "recall": float(f"{recall:.4f}"),
                    "f1": float(f"{f1:.4f}"),
                    "precision": float(f"{prec:.4f}")
                }
  
                self.stop(metrics[self.TARGET])

                if self.STOP:
                     break

                print(f'\n[Stage {self.stage}]: train loss: {metrics["train_loss"]} | val loss: {metrics["val_loss"]} | precision: {metrics["precision"]:.4f} |acc: {metrics["acc"]} | recall: {metrics["recall"]} | f1: {metrics["f1"]} | best {config["TARGET"]}: {self.best}')
            
        return

