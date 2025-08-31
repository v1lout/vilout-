import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2

def visualize_stn_performance(model, dataloader, device, num_examples=3):
    """Visualize STN ROI extraction performance"""
    model.eval()
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_examples:
                break
                
            image = batch['image'][0].unsqueeze(0).to(device)
            male = batch['male'][0].unsqueeze(0).to(device)
            chronological_age = batch['chronological_age'][0].unsqueeze(0).to(device)
            
            # Get ROIs from each STN
            rois = []
            for stn in model.stns:
                roi, _ = stn(image)
                rois.append(roi)
            
            # Create visualization
            fig, axes = plt.subplots(2, model.num_stn + 1, figsize=(15, 6))
            
            # Display original image
            original_image = image[0].cpu().permute(1, 2, 0).numpy()
            original_image = original_image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            original_image = np.clip(original_image, 0, 1)
            
            axes[0, 0].imshow(original_image)
            axes[0, 0].set_title('Original Image', fontsize=10)
            axes[0, 0].axis('off')
            
            # Display each STN's ROI
            for stn_idx in range(model.num_stn):
                roi = rois[stn_idx][0].cpu().permute(1, 2, 0).numpy()
                roi = (roi - roi.min()) / (roi.max() - roi.min() + 1e-8)  # Normalize for display
                
                axes[0, stn_idx + 1].imshow(roi)
                axes[0, stn_idx + 1].set_title(f'STN {stn_idx} ROI', fontsize=10)
                axes[0, stn_idx + 1].axis('off')
            
            plt.tight_layout()
            plt.show()

def plot_training_history(train_losses, val_maes, experiment_dir):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot training loss
    ax1.plot(train_losses, label='Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot validation MAE
    ax2.plot(val_maes, label='Validation MAE', color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE (years)')
    ax2.set_title('Validation MAE')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{experiment_dir}/training_history.png')
    plt.close()