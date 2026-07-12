
# =======================  Imports =======================
from torchvision import models
from torch import optim
import torch.nn as nn
import torch
import os
from yaml import safe_load

from data import make_loaders
from MODEL import Model

# ========================= CONFIG =======================
with open("config.yaml", "r") as f:
    config = safe_load(f)

# ============================ MODEL =======================
model = models.efficientnet_b2(weights= models.EfficientNet_B2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 365)

model.to(config["DEVICE"], memory_format= torch.channels_last)

# =========================== Init a vars ===================
criterion = nn.CrossEntropyLoss(label_smoothing= 0.1)
scaler = torch.amp.GradScaler()
checkpoint_exist = os.path.exists("models/last.pth")

if config["SKIP"]:
    stage = 2
else:
    stage = 1

if __name__ == "__main__":
    """ Starting 🚩"""
    try:
        train_loader, val_loader = make_loaders()
        if stage == 1:
            # Init a optimizer, scheduler and model class

            for param in model.features.parameters():
                    param.requires_grad = False

            optimizer = optim.SGD(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr= config["LR"],
                    weight_decay= config["WEIGHT_DECAY"],
                    momentum= 0.9,
                    nesterov= True
                    )
        else:
            optimizer = optim.SGD(
                    model.parameters(),
                    lr= config["LR"]*0.1,
                    weight_decay= config["WEIGHT_DECAY"],
                    momentum= 0.9,
                    nesterov= True
            )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= config["EPOCHS"]//2)

        model_class = Model(model, optimizer, scheduler, train_loader, val_loader, criterion, scaler, stage)

# =========================== Load checpoint ===================
        if checkpoint_exist:
            checkpoint = torch.load("models/last.pth")

            model_class.model.load_state_dict(checkpoint["model"])
            model_class.optimizer.load_state_dict(checkpoint["optim"])
            model_class.scheduler.load_state_dict(checkpoint["scheduler"])
            model_class.epoch = checkpoint["epoch"]
            model_class.best = checkpoint["best"]
            model_class.stage = checkpoint["stage"]

        if model_class.stage == 1:
                
            print("===Stage 1: only classifier===\n")
            model_class.train_stage()

            model_class.stage = 2

        elif model_class.stage == 2:
            if not checkpoint_exist:
                for param in model.features.parameters():
                    param.requires_grad = True
            
                model_class.optimizer = optim.SGD(
                        model_class.model.parameters(),
                        lr= config["LR"]*0.1,
                        weight_decay= config["WEIGHT_DECAY"],
                        momentum= 0.9,
                        nesterov= True
                )

                model_class.scheduler = optim.lr_scheduler.CosineAnnealingLR(model_class.optimizer, T_max= config["EPOCHS"]//2)

            print("\n===Stage 2: all model===\n")
            model_class.train_stage()

    except KeyboardInterrupt:
        print("\n🛑 Прервано пользователем. Закрываю DataLoader воркеры...")
        # закрываем воркеров руками
        if getattr(train_loader, "_iterator", None) is not None:
            train_loader._iterator._shutdown_workers()
        if getattr(val_loader, "_iterator") is not None:
            val_loader._iterator._shutdown_workers()
        exit(0)
