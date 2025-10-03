from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import torch.nn as nn

# Metric collectors (populated during a run)
train_losses = []
train_acc = []


def train_transforms(augment: bool = False):
    """Return a torchvision.transforms.Compose for training.

    If augment=True, a small set of lightweight augmentations are added
    (rotation / small translation). These are safe for MNIST and help generalization.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.247, 0.243, 0.261)
    if augment:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.CoarseDropout(
                max_holes=1, max_height=16, max_width=16,
                fill_value=mean, p=0.5
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()   # converts HWC numpy → CHW torch.float32
        ])
    else:
        return A.Compose([
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])



def test_transforms():
    """Return deterministic transforms for evaluation / test sets.

    Usually this is just ToTensor + Normalize. Kept as a helper so callers can
    explicitly use the same normalization as training without accidental augmentations.
    """
    return A.Compose([
    A.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ToTensorV2()
])


def train(model, device, train_loader, optimizer, epoch):
    model.train()
    pbar = tqdm(train_loader)
    correct = 0
    processed = 0
    for batch_idx, (data, target) in enumerate(pbar):
        # get samples
        data, target = data.to(device).float() / 255.0 , target.to(device)

        # Init
        optimizer.zero_grad()

        # Predict
        y_pred = model(data)

        # Calculate loss
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        loss = criterion(y_pred, target)
        # loss = F.cross_entropy(y_pred, target)

        train_losses.append(loss)

        # Backpropagation
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Update pbar-tqdm
        pred = y_pred.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
        correct += pred.eq(target.view_as(pred)).sum().item()
        processed += len(data)

        pbar.set_description(desc= f'Loss={loss.item()} Batch_id={batch_idx} Accuracy={100*correct/processed:0.2f}')
        train_acc.append(100*correct/processed)


class AlbumentationsDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        image = np.array(image)
        if self.transform:
            image = self.transform(image=image)['image']
        return image, label

    def __len__(self):
        return len(self.dataset)