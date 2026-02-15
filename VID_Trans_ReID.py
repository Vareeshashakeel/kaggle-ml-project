import os
import argparse
import torch
import torch.nn as nn
from torch.cuda import amp
from torch.optim import Adam

from Dataloader import dataloader
from VID_Trans_model import VID_Trans

# If you have your own loss file, we try to import it.
# If not present / mismatch, we still run CrossEntropy + simple Triplet disabled.
try:
    from Loss_fun import TripletLoss
    HAS_TRIPLET = True
except Exception:
    HAS_TRIPLET = False


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--Dataset_name", default="Mars", type=str, help="Dataset key: Mars / iLIDSVID / PRID")
    parser.add_argument("--pretrainpath", default="", type=str, help="Path to pretrained ViT .pth")
    parser.add_argument("--no_cam", action="store_true", help="Disable camera metadata (camera-agnostic)")
    parser.add_argument("--epochs", default=1, type=int, help="Increase later (e.g., 60/120)")
    parser.add_argument("--lr", default=3e-4, type=float)
    parser.add_argument("--output_dir", default="/kaggle/working/outputs", type=str)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ensure_dir(args.output_dir)
    weights_dir = ensure_dir(os.path.join(args.output_dir, "weights"))

    # --- Load data ---
    train_loader, num_query, num_classes, camera_num, view_num, q_val_set, g_val_set = dataloader(args.Dataset_name)

    # --- Build model ---
    pretrainpath = args.pretrainpath if str(args.pretrainpath).strip() != "" else None
    model = VID_Trans(
        num_classes=num_classes,
        camera_num=camera_num,
        pretrainpath=pretrainpath,
        no_cam=args.no_cam
    ).to(device)

    # --- Losses ---
    ce = nn.CrossEntropyLoss()
    triplet = TripletLoss(margin=0.3) if HAS_TRIPLET else None

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scaler = amp.GradScaler()

    model.train()
    for epoch in range(args.epochs):
        for it, batch in enumerate(train_loader):
            # train_loader returns: (img, pid, cam, labels2) in your code
            img, pid, target_cam, labels2 = batch
            img = img.to(device)
            pid = pid.to(device)
            target_cam = target_cam.to(device) if torch.is_tensor(target_cam) else target_cam

            optimizer.zero_grad(set_to_none=True)

            with amp.autocast(enabled=(device == "cuda")):
                if args.no_cam:
                    scores, feats, a_vals = model(img, pid, cam_label=None)
                else:
                    scores, feats, a_vals = model(img, pid, cam_label=target_cam)

                # scores is list: [global, p1, p2, p3, p4]
                loss_id = 0.0
                for s in scores:
                    loss_id = loss_id + ce(s, pid)

                # Triplet (optional; depends on your Loss_fun.py)
                loss_tri = 0.0
                if triplet is not None:
                    # feats is list: [global_feat, part1, part2, part3, part4]
                    for f in feats:
                        loss_tri = loss_tri + triplet(f, pid)[0]  # common TripletLoss returns (loss, ...)
                loss = loss_id + loss_tri

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if it % 20 == 0:
                print(f"Epoch {epoch+1}/{args.epochs}  Iter {it}/{len(train_loader)}  Loss: {loss.item():.4f}  (ID={float(loss_id):.4f}, TRI={float(loss_tri):.4f})")

        # save each epoch
        save_path = os.path.join(weights_dir, f"{args.Dataset_name}_epoch{epoch+1}_noCam{int(args.no_cam)}.pth")
        torch.save(model.state_dict(), save_path)
        print("Saved:", save_path)

    print("[DONE] Training finished.")


if __name__ == "__main__":
    main()
