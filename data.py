from torchvision import datasets, transforms


# ============= DATA ===============
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness= 0.2,contrast= 0.2, saturation= 0.2, hue= 0.1),  
    transforms.ToTensor(),
    transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
    )
])

train_ds = datasets.Places365(root= config["PATH_DS"], split= "train-standard", transform= train_tf, download= True)
val_ds = datasets.Places365(root= config["PATH_DS"], split= "val", transform= val_tf, download= True)

# ========= LOADERS ==============
def make_loaders():
    t_ld = DataLoader(
        train_ds,
        batch_size= config["BATCH"],
        shuffle= True,
        persistent_workers= True,
        num_workers= 8 ,
        pin_memory= True,
        collate_fn= cutmix_collate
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

