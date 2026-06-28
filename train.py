
from plot import plot_train
from torchvision import models
from torch import optim
import torch.nn as nn
import torch
import os
from yaml import safe_load

from data import make_loaders

# ========================= CONFIG =======================
with open("config.yaml", "r") as f:
    config = safe_load(f)

# ============================ MODEL =======================
model = models.efficientnet_b2(weights= models.EfficientNet_B2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 365)

if os.path.exists("models/best.pth"):
    model.load_state_dict(torch.load("models/best.pth"))

model.to(config["DEVICE"], memory_format= torch.channels_last)

criterion = nn.CrossEntropyLoss(label_smoothing= 0.1)

scaler = torch.amp.GradScaler()

if __name__ == "__main__":
    """ Starting 🚩"""
    try:
        train_loader, val_loader = make_loaders()
        
            
        for param in model.features.parameters():
            param.requires_grad = False
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr= config["LR"], weight_decay= config["WEIGHT_DECAY"], momentum= 0.9, nesterov= True
            )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= config["EPOCHS"]//2)

        print("===Stage 1: only classifier===\n")
        best, new_train, new_val = train_stage(
                    model,
                    config,
                    config["LOGS_F"],
                    1,
                    optimizer,
                    scheduler,
                    train_loader,
                    val_loader
                    )
        plot_train(config["LOGS_F"])


        for param in model.features.parameters():
            param.requires_grad = True
        optimizer = optim.SGD(
                model.parameters(),
                lr= config["LR"]*0.1, weight_decay= config["WEIGHT_DECAY"], momentum= 0.9, nesterov= True)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= config["EPOCHS"]//2)

        print("\n===Stage 2: all model===\n")
        _, _, _ = train_stage(
                model,
                config,
                config["LOGS_S"],
                2,
                optimizer,
                scheduler,
                new_train,
                new_val
                )
        plot_train(config["LOGS_S"])
    except KeyboardInterrupt:
        print("\n🛑 Прервано пользователем. Закрываю DataLoader воркеры...")
        # закрываем воркеров руками
        if getattr(train_loader, "_iterator", None) is not None:
            train_loader._iterator._shutdown_workers()
        if getattr(val_loader, "_iterator") is not None:
            val_loader._iterator._shutdown_workers()
        exit(0)