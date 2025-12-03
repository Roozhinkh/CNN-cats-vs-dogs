import argparse
from pathlib import Path
import torch
from torch import optim
from torch.optim.lr_scheduler import StepLR
from models import SimpleCNN
from datasets import get_dataloaders
from utils import train_one_epoch, evaluate, evaluate_full, plot_curves, count_params

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def main():
    p = argparse.ArgumentParser(description="Train a CNN on an image dataset.")
    p.add_argument("--dataset", type=str, default="cifar10",
                   choices=["cifar10", "fashion_mnist", "caltech101", "imagefolder"],
                   help="Vilket dataset som ska användas.")
    p.add_argument("--data-dir", type=str, default="./data",
                   help="Katalog för datasets (eller rotmapp för imagefolder).")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--img-size", type=int, default=32, help="32 för CIFAR/Fashion-MNIST, 128 föreslås för Caltech101.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--augment", action="store_true", help="Aktivera data augmentation.")
    p.add_argument("--patience", type=int, default=5, help="Early stopping patience (valideringsförlust).")
    p.add_argument("--out", type=str, default="./outputs", help="Var artefakter sparas.")
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, class_names, in_channels = get_dataloaders(
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        augment=args.augment,
    )

    model = SimpleCNN(in_channels=in_channels, num_classes=len(class_names), dropout=args.dropout).to(device)
    print(f"Parametrar: {count_params(model):,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = float("inf")
    bad_epochs = 0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.pt"

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type != "cpu"))

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, scaler=scaler)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history["train_loss"].append(tr_loss); history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc);   history["val_acc"].append(val_acc)
        print(f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  |  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(),
                        "in_channels": in_channels,
                        "num_classes": len(class_names)}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping!")
                break

        scheduler.step()

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])

    plot_curves(history, out_dir)

    test_acc, cm, report = evaluate_full(model, test_loader, device, class_names, out_dir)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print("\nClassification report:\n", report)
    print(f"\nSparat i: {out_dir.resolve()}\n- best_model.pt\n- loss_curve.png\n- acc_curve.png\n- confusion_matrix.png / .csv\n- classification_report.txt")

if __name__ == "__main__":
    main()
