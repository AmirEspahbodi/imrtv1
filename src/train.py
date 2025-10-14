# image_retrieval/train.py

import torch
import os
from pathlib import Path

# --- Import project components ---
from src.config import cfg
from src.data.dataset import CarAccessoriesDataset, get_transforms
from src.models.architecture import MultiViewModel
from src.losses.proxy_anchor import ProxyAnchorLoss
from src.engine.core import Trainer

def main():
    """Main function to orchestrate the training process."""
    
    # --- Setup ---
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create directory for saving checkpoints
    checkpoint_dir = Path("./checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    # --- Data Pipeline ---
    # A crucial step for robustness is creating a proper stratified train/validation split.
    # This ensures that all images of a single product belong exclusively to either the
    # training or validation set, preventing data leakage[cite: 331].
    # For simplicity here, we'll instantiate two separate datasets. In a real project,
    # you would use `torch.utils.data.random_split` on a single master dataset.
    
    # NOTE: Replace 'path/to/train_data' and 'path/to/val_data' with your actual paths
    train_transform = get_transforms(cfg.data.image_size)
    val_transform = get_transforms(cfg.data.image_size)
    
    train_dataset = CarAccessoriesDataset(
        data_path='E:\\imrtv2\\augmented_car_accessories_dataset\\train', 
        num_views=cfg.data.num_views, 
        transform=train_transform,
        is_train=True
    )
    val_dataset = CarAccessoriesDataset(
        data_path='E:\\imrtv2\\augmented_car_accessories_dataset\\validation', 
        num_views=cfg.data.num_views, 
        transform=val_transform,
        is_train=False
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )

    # --- Model, Loss, Optimizer ---
    model = MultiViewModel(cfg.model).to(device)
    loss_fn = ProxyAnchorLoss(
        num_classes=cfg.loss.num_classes,
        embedding_dim=cfg.loss.embedding_dim,
        margin=cfg.loss.margin,
        alpha=cfg.loss.alpha
    ).to(device)
    
    # We combine model and loss parameters for the optimizer
    # This is necessary because the loss function contains learnable proxies
    params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = torch.optim.AdamW(
        params, 
        lr=cfg.training.learning_rate, 
        weight_decay=cfg.training.weight_decay
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(train_loader) * cfg.training.epochs
    )
    scaler = torch.cuda.amp.GradScaler()

    # --- Training ---
    trainer = Trainer(model, loss_fn, optimizer, device, scheduler, scaler)
    
    best_accuracy = 0.0
    for epoch in range(1, cfg.training.epochs + 1):
        print(f"\n--- Epoch {epoch}/{cfg.training.epochs} ---")
        
        train_loss = trainer.train_one_epoch(train_loader)
        eval_metrics = trainer.evaluate(val_loader)
        
        print(f"Epoch {epoch} Summary: "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {eval_metrics['val_loss']:.4f}, "
              f"Proxy Accuracy: {eval_metrics['proxy_accuracy']:.4f}")
              
        # --- Checkpointing ---
        if eval_metrics['proxy_accuracy'] > best_accuracy:
            best_accuracy = eval_metrics['proxy_accuracy']
            print(f"New best accuracy! Saving model to {checkpoint_dir}/best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(), # Save proxies as well
                'accuracy': best_accuracy
            }, checkpoint_dir / "best_model.pth")

if __name__ == "__main__":
    import os
    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
    main()