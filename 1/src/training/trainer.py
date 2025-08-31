import torch
import torch.optim as optim
from tqdm import tqdm
import os
import yaml
from datetime import datetime

from ..models.losses import HuberLoss
from ..utils.metrics import calculate_mae, calculate_accuracy

class Trainer:
    def __init__(self, model, train_loader, val_loader, config, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Loss function
        self.criterion = HuberLoss(delta=config['training']['huber_delta'])
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=config['training']['initial_lr'], 
            weight_decay=config['training']['weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=config['training']['lr_step_size'], 
            gamma=config['training']['lr_gamma']
        )
        
        # Create experiment directory
        self.experiment_dir = self._create_experiment_dir()
        
        # Training state
        self.best_val_mae = float('inf')
        self.current_epoch = 0

    def _create_experiment_dir(self):
        """Create experiment directory with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"{self.config['experiment']['name']}_{timestamp}"
        experiment_dir = os.path.join(self.config['experiment']['save_dir'], experiment_name)
        
        os.makedirs(experiment_dir, exist_ok=True)
        os.makedirs(os.path.join(experiment_dir, 'checkpoints'), exist_ok=True)
        os.makedirs(os.path.join(experiment_dir, 'logs'), exist_ok=True)
        
        # Save config
        with open(os.path.join(experiment_dir, 'config.yaml'), 'w') as f:
            yaml.dump(self.config, f)
        
        return experiment_dir

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            images = batch['image'].to(self.device)
            bone_ages = batch['bone_age'].to(self.device)
            males = batch['male'].to(self.device)
            chronological_ages = batch['chronological_age'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predicted_ages, _ = self.model(images, males, chronological_ages)
            loss = self.criterion(predicted_ages, bone_ages)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            
            # Update statistics
            total_loss += loss.item()
            
            # Update progress bar
            if batch_idx % self.config['experiment']['log_interval'] == 0:
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{self.scheduler.get_last_lr()[0]:.6f}'
                })
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss

    def validate(self):
        """Validate the model"""
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                bone_ages = batch['bone_age'].to(self.device)
                males = batch['male'].to(self.device)
                chronological_ages = batch['chronological_age'].to(self.device)
                
                predicted_ages, _ = self.model(images, males, chronological_ages)
                
                all_preds.extend(predicted_ages.cpu().numpy())
                all_targets.extend(bone_ages.cpu().numpy())
        
        mae = calculate_mae(all_preds, all_targets)
        accuracy = calculate_accuracy(all_preds, all_targets, tolerance=12.0)  # ±1 year
        
        return mae, accuracy

    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_mae': self.best_val_mae,
            'config': self.config
        }
        
        checkpoint_path = os.path.join(self.experiment_dir, 'checkpoints', f'checkpoint_epoch_{self.current_epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.experiment_dir, 'checkpoints', 'best_model.pth')
            torch.save(checkpoint, best_path)

    def train(self):
        """Main training loop"""
        for epoch in range(self.config['training']['num_epochs']):
            self.current_epoch = epoch
            
            # Train for one epoch
            train_loss = self.train_epoch()
            
            # Validate
            val_mae, val_accuracy = self.validate()
            
            # Print epoch results
            print(f'Epoch {epoch + 1}/{self.config["training"]["num_epochs"]}: '
                  f'Train Loss: {train_loss:.4f}, '
                  f'Val MAE: {val_mae:.3f} years, '
                  f'Val Acc: {val_accuracy:.2f}%')
            
            # Save checkpoint
            is_best = val_mae < self.best_val_mae
            if is_best:
                self.best_val_mae = val_mae
            
            if (epoch + 1) % self.config['experiment']['save_interval'] == 0 or is_best:
                self.save_checkpoint(is_best=is_best)
        
        print(f'Training completed! Best Val MAE: {self.best_val_mae:.3f} years')