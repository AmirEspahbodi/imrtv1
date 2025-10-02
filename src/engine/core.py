# image_retrieval/engine/core.py

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Any

class Trainer:
    """
    Encapsulates the training and evaluation logic for the retrieval model.
    """
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optimizer,
        device: str,
        scheduler: Any = None,
        scaler: torch.cuda.amp.GradScaler = None,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.scaler = scaler

    def train_one_epoch(self, dataloader: DataLoader) -> float:
        """
        Performs one full epoch of training.
        """
        self.model.train()
        total_loss = 0.0
        progress_bar = tqdm(dataloader, desc="Training", colour="green")

        for batch in progress_bar:
            images = batch["images"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=self.scaler is not None):
                embeddings = self.model(images)
                loss = self.loss_fn(embeddings, labels)

            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            if self.scheduler:
                self.scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / len(dataloader)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Performs evaluation on the validation set.
        For validation, we compute a proxy-based accuracy: for each image, is
        its closest proxy the one corresponding to its true class? This is a
        good indicator of embedding space quality.
        """
        self.model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        # Get normalized proxies from the loss function module
        proxies = torch.nn.functional.normalize(self.loss_fn.proxies, p=2, dim=1)
        
        progress_bar = tqdm(dataloader, desc="Evaluating", colour="yellow")
        for batch in progress_bar:
            images = batch["images"].to(self.device)
            labels = batch["label"].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.scaler is not None):
                embeddings = self.model(images)
                loss = self.loss_fn(embeddings, labels)
            
            # Calculate proxy-based accuracy
            cos_sim = torch.matmul(embeddings, proxies.T)
            predicted_labels = torch.argmax(cos_sim, dim=1)
            
            correct_predictions += (predicted_labels == labels).sum().item()
            total_samples += labels.size(0)
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_samples
        
        return {"val_loss": avg_loss, "proxy_accuracy": accuracy}