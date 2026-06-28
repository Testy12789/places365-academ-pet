import torch
import torch.nn as nn
from yaml import safe_load
from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np

from data import make_loaders

with open("config.yaml", "r") as f:
    config = safe_load(f)

class MODEL(nn.Module):

    def __init__(self, model, optim, t_ld, v_ld, criterion, scaler, log_path):
        self.model = model
        self.optim = optim
        self.criterion = criterion
        self.scheduler = scheduler
        self.scaler = scaler

        self.t_ld = t_ld
        self.v_ld = v_ld

        self.epoch = 0
        self.no_improve = 0
        self.best = 0
        self.STOP = False
        self.log_path = log_path

        for key, value in config.item():
            key = f"{key}".lower()
            self.key = value

    # ================== CUTMIX UTILS ============
    def cutmix_collate(batch):
        alpha = self.cutmix_alpha
        imgs = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])

        lam = np.random.beta(alpha, alpha)
        batch_size = imgs.size(0)
        index = torch.randperm(batch_size)

        y_a, y_b = labels, labels[index]
        # rectangle
        W, H = imgs.size(2), imgs.size(3)
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        imgs[:, :, bbx1:bbx2, bby1:bby2] = imgs[index, :, bbx1:bbx2, bby1:bby2]
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))

        return imgs, y_a, y_b, lam


    def cutmix_criterion(pred, y_a, y_b, lam):
        """cutmix loss on batch"""
        return lam * self.criterion(pred, y_a) + (1 - lam) * self.criterion(pred, y_b)

    # ======================= TRAIN / VALIDATION ===============================
    def train_epoch():
        """ 1 pass with CutMix"""
        self.model.train()
        running_loss = 0.0
        for imgs, y_a, y_b, lam in tqdm(self.t_ld, desc= f"Epoch[{self.epoch+1}/{self.epochs}]", ascii= "-#", ncols= 120):
            imgs, y_a, y_b = imgs.to(self.device), y_a.to(self,device), y_b.to(self.device)

            self.optim.zero_grad()
            with torch.amp.autocast(self.device):
                outputs = self.model(imgs)
                loss = self.cutmix_criterion(outputs, y_a, y_b, lam)

            # 🔹 scale → backward → step
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
   

            running_loss += loss.item()
        
        train_loss = running_loss / len(self.t_ld)
        return train_loss

    def validate():
            """ Validation """
            self.model.eval()
            corect, total, running_loss = 0.0, 0.0, 0.0
            all_labels, all_probs, all_preds = [], [], []
            with torch.no_grad():
                for imgs, labels in tqdm(self.v_ld, desc= "validation", ascii= "-#", ncols= 120):
                    imgs, labels = imgs.to(self.device), labels.to(self.device)

                    outputs = self.model(imgs)
                    loss = self.criterion(outputs, labels)

                    running_loss += loss.item()

                    probs = torch.softmax(outputs, dim= 1)
                    preds = torch.argmax(outputs, dim= 1)
                    corect += (preds == labels).sum().item()
                    total += labels.size(0)

                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())

                val_loss = running_loss / len(self.v_ld)
                acc = corect / total
                recal = recall_score(all_labels, all_preds, average= "weighted")
                f1 = f1_score(all_labels, all_preds, average= "weighted")
                prec = precision_score(all_labels, all_preds, average= "weighted", zero_division= 0)
            

                return val_loss, acc, recal, f1, prec

    # ============= EARLY STOP ==================== 
    def stop():
        """ Early stop with checkpoint """

        if target > self.best + self.min_delta:
            self.best = target
            self.no_improve = 0
            if self.save_weights:
                os.makedirs("models", exist_ok=True)
                torch.save({
                    "model":     self.model.state_dict(),
                    "optim":     self.optim.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "epoch":     self.epoch,
                    "stage":     self.stage,
                    "best":      self.best,
                }, "models/best.pth")
        else:
            self.no_improve += 1
            if self.no_improve == self.patience:
                if self.save_weights:
                    os.makedirs("models", exist_ok=True)
                    torch.save({
                        "model":     self.model.state_dict(),
                        "optim":     self.optim.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "epoch":     self.epoch,
                        "stage":     self.stage,
                        "best":      self.best,
                    }, "models/last.pth")
                self.STOP = True


    def train_stage():
        """ 1 stage pass """
        for epoch in range(self.epochs//2):
                self.epoch = epoch
            
                if self.skip:
                    print(f"⛔️ Stop flag is active! Starting stage {stage+1}")
                    self.skip = False
                    try:
                        if hasattr(train_loader, "_iterator") and train_loader._iterator is not None:
                            train_loader._iterator._shutdown_workers()
                        if hasattr(val_loader, "_iterator") and val_loader._iterator is not None:
                            val_loader._iterator._shutdown_workers()
                    except Exception:
                        pass

                    new_train_loader = make_train_loader()
                    new_val_loader = make_val_loader()
                    return None, new_train_loader, new_val_loader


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

                if self.save_weights:
                    os.makedirs("logs", exist_ok= True)
                    if os.path.exists(self.log_path):
                        with open(self.log_path, "r") as f:
                            history = json.load(f)

                    else:
                        history = {"train_loss": [], "val_loss": [], "acc": [], "recall": [], "f1": [], "precision": []}

                    for k in history.keys():
                        history[k].append(metrics[k])
            
                    with open(log_path, "w") as f:
                        json.dump(history, f, indent= 1)
            
            
                self.stop()

                if self.STOP:
                     break

                print(f'\n[Stage {self.stage}]: train loss: {metrics["train_loss"]} | val loss: {metrics["val_loss"]} | precision: {metrics["precision"]:.4f} |acc: {metrics["acc"]} | recall: {metrics["recall"]} | f1: {metrics["f1"]} | best {config["TARGET"]}: {config["BEST_TARGET"]}')
            
        return self.best_target, self.t_ld, self.v_ld

