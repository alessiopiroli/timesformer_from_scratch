import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from timesformer.dataset.UCF11_dataset import UCF11Dataset
from timesformer.dataset.UCF50_dataset import UCF50Dataset
from timesformer.model.timesformer_model import TimeSformer
from timesformer.utils.misc import get_device, log_epoch, log_model, setup_logging


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_epochs = self.cfg.TRAINER.n_epochs
        self.batch_size = self.cfg.TRAINER.batch_size
        self.lr = float(self.cfg.TRAINER.lr)
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.loss_fn = nn.CrossEntropyLoss()
        self.build_dataloaders()
        self.training_steps = 1
        self.validation_steps = 1

    def build_model(self):
        self.device = get_device(self.logger)
        self.model = TimeSformer(self.cfg).to(self.device)
        log_model(self.cfg, self.logger, self.model, self.device)

    def build_dataloaders(self):
        if self.cfg.DATA.dataset == "UCF11_updated_mpg":
            self.train_dataset = UCF11Dataset(self.cfg, split="train")
            self.val_dataset = UCF11Dataset(self.cfg, split="val")
        elif self.cfg.DATA.dataset == "UCF50":
            self.train_dataset = UCF50Dataset(self.cfg, split="train")
            self.val_dataset = UCF50Dataset(self.cfg, split="val")
        else:
            raise ValueError(f"Could not recognize split dataset {self.cfg.DATA.dataset}")

        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def train(self):
        for epoch in range(self.n_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_loss, accuracy = self.validate_one_epoch(epoch)

            log_epoch(
                self.logger,
                self.writer,
                epoch,
                self.n_epochs,
                train_loss,
                val_loss,
                accuracy,
                self.experiment_dir,
                self.model,
            )

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Training epoch {epoch+1}")

        for videos, labels in pbar:
            self.optimizer.zero_grad()
            videos, labels = videos.to(self.device), labels.to(self.device)
            predictions = self.model(videos)
            loss = self.loss_fn(predictions, labels)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            self.writer.add_scalar("Training-Loss-Step", loss.item(), self.training_steps)
            self.training_steps += 1

        return total_loss / len(self.train_loader)

    def validate_one_epoch(self, epoch):
        self.model.eval()
        n_correct_preds = 0
        n_samples = 0
        total_loss = 0.0
        avg_loss = 0.0

        pbar = tqdm(self.val_loader, desc=f"Validating epoch {epoch+1}")

        with torch.no_grad():
            for videos, labels in pbar:
                videos, labels = videos.to(self.device), labels.to(self.device)
                predictions = self.model(videos)
                loss = self.loss_fn(predictions, labels)
                total_loss += loss.item()
                n_correct_preds += (torch.argmax(predictions, dim=-1) == labels).sum().item()
                n_samples += labels.shape[0]
                self.writer.add_scalar("Validation-Loss-Step", loss.item(), self.validation_steps)
                self.validation_steps += 1

            avg_loss = total_loss / len(self.val_loader)
            accuracy = n_correct_preds / n_samples

            return avg_loss, accuracy
