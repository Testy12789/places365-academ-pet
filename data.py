from torchvision import datasets 
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from yaml import safe_load
import torch

with open("config.yaml", "r") as f:
    config = safe_load(f)

cutmix = v2.CutMix(alpha=config["CUTMIX_ALPHA"], num_classes=config["NUM_CLASSES"])
mixup = v2.MixUp(alpha=0.8, num_classes=config["NUM_CLASSES"])

# WARNING: We use RandomChoice because applying both CutMix and MixUp 
# to the same image simultaneously ruins the training sample (creates pure noise).
cutmix_mixup = v2.RandomChoice([cutmix, mixup]) 

train_tf = v2.Compose([
    v2.Identity(),
    v2.Resize((224, 224)),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness= 0.2,contrast= 0.2, saturation= 0.2, hue= 0.1),  
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
])

val_tf = v2.Compose([
    v2.Resize((224, 224)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
    )
])

train_ds = datasets.Places365(root= config["PATH_DS"], split= "train-standard", transform= train_tf, download= True)
val_ds = datasets.Places365(root= config["PATH_DS"], split= "val", transform= val_tf, download= True)

def make_loaders():
    t_ld = DataLoader(
        train_ds,
        batch_size= config["BATCH"],
        shuffle= True,
        persistent_workers= True,
        num_workers= 8 ,
        pin_memory= True,
        )

    v_ld =  DataLoader(
        val_ds,
        batch_size= config["BATCH"],
        persistent_workers= True,
        shuffle= False,
        num_workers= 8,
        pin_memory= True
        )
    return t_ld, v_ld

