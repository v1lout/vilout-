import torch
import yaml
from src.data_processing.dataset import create_data_loaders
from src.models.stresnet import STResNetWithFeatureFusion
from src.training.trainer import Trainer

def load_config(config_path="configs/default.yaml"):
    """Load configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # Load configuration
    config = load_config()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        config['data']['train_csv'],
        config['data']['val_csv'],
        batch_size=config['data']['batch_size'],
        img_size=config['data']['img_size'],
        num_workers=config['data']['num_workers']
    )
    
    # Create model
    model = STResNetWithFeatureFusion(
        num_stn=config['model']['num_stn'],
        pretrained=config['model']['pretrained']
    ).to(device)
    
    # Print model summary
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer and start training
    trainer = Trainer(model, train_loader, val_loader, config, device)
    trainer.train()

if __name__ == "__main__":
    main()