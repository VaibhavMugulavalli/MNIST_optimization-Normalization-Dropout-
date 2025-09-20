import math
import platform
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---- Targets / Config ----
TARGET_ACC   = 0.994
MAX_EPOCHS   = 20
TRAIN_BS     = 512
TEST_BS      = 4096
BASE_LR      = 3e-3
MAX_LR       = 6e-3
WEIGHT_DECAY = 1e-4
SEED         = 123
torch.manual_seed(SEED)

# ---- Model: channels kept under 20k params ----
class Net(nn.Module):
    """
    Matches your Colab topology:
      conv1, conv2 -> pool
      conv3, conv4 -> pool
      conv5, conv6, conv7 (valid 3x3) -> [B,10,1,1] -> view -> log_softmax
    Channels: 1 -> 12 -> 20 -> 20 -> 20 -> 24 -> 18 -> 10
    """
    def __init__(self):
        super().__init__()
        # padded convs + BN
        self.conv1 = nn.Conv2d(1, 12, 3, padding=1, bias=False)  # 1 -> 12
        self.bn1   = nn.BatchNorm2d(12)
        self.conv2 = nn.Conv2d(12, 20, 3, padding=1, bias=False) # 12 -> 20
        self.bn2   = nn.BatchNorm2d(20)
        self.pool1 = nn.MaxPool2d(2, 2)                          # 28 -> 14

        self.conv3 = nn.Conv2d(20, 20, 3, padding=1, bias=False) # 20 -> 20
        self.bn3   = nn.BatchNorm2d(20)
        self.conv4 = nn.Conv2d(20, 20, 3, padding=1, bias=False) # 20 -> 20
        self.bn4   = nn.BatchNorm2d(20)
        self.pool2 = nn.MaxPool2d(2, 2)                          # 14 -> 7

        # final three VALID 3x3 convs (7→5→3→1)
        self.conv5 = nn.Conv2d(20, 24, 3, bias=False)            # 7->5
        self.conv6 = nn.Conv2d(24, 18, 3, bias=False)            # 5->3
        self.conv7 = nn.Conv2d(18, 10, 3, bias=False)            # 3->1

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)

        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = self.conv7(x)                  # [B,10,1,1]
        x = x.view(-1, 10)
        return F.log_softmax(x, dim=1)

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for data, target in loader:
        data   = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        out = model(data)
        loss_sum += F.nll_loss(out, target, reduction="sum").item()
        pred = out.argmax(1)
        correct += (pred == target).sum().item()
        total   += target.size(0)
    return loss_sum/total, correct/total

def main():
    # ---- Device / loaders ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    num_workers = 0 if platform.system() == "Windows" else 2
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_tfms = transforms.Compose([
        transforms.RandomCrop(28, padding=2),  # light translation only
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_tfms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_ds = datasets.MNIST("./data", train=True, download=True, transform=train_tfms)
    test_ds  = datasets.MNIST("./data", train=False, download=True, transform=test_tfms)

    train_loader = DataLoader(train_ds, batch_size=TRAIN_BS, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    test_loader  = DataLoader(test_ds, batch_size=TEST_BS, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)

    # ---- Model / opt / sched ----
    model = Net().to(device)
    params = count_params(model)
    assert params < 20_000, f"Param budget exceeded: {params}"
    print(f"Trainable parameters: {params}")

    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        epochs=MAX_EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.2,
        anneal_strategy='cos',
        final_div_factor=20.0,
    )

    # ---- Train ≤20 epochs (early stop at 99.4%) ----
    best_acc, best_epoch = 0.0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        run_loss = 0.0
        for data, target in train_loader:
            data   = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            out = model(data)
            loss = F.nll_loss(out, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            run_loss += loss.item() * data.size(0)

        val_loss, val_acc = evaluate(model, test_loader, device)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch

        print(f"Epoch {epoch:2d}/{MAX_EPOCHS} "
              f"- train_loss: {run_loss/len(train_loader.dataset):.4f} "
              f"- val_loss: {val_loss:.4f} - val_acc: {100*val_acc:.2f}%")

        if val_acc >= TARGET_ACC:
            print(f"Target {100*TARGET_ACC:.2f}% reached at epoch {epoch}. Stopping early.")
            break

    print(f"Best Val Accuracy: {100*best_acc:.2f}% at epoch {best_epoch} "
          f"on {device.type.upper() if device.type=='cuda' else device.type}.")

if __name__ == "__main__":
    main()
