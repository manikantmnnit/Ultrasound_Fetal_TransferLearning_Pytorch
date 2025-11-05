import torchvision.transforms as v2
import PIL.Image as Image
from dataclasses import dataclass
from collections import Counter
import torch
from torch.utils.data import random_split
from torch.utils.data import DataLoader
from typing import Tuple
from torchvision import transforms






# crop the image
@dataclass
class CroppedImage:

    """Crops the given PIL Image by removing specified pixels from the top and left sides."""
    top: int = 0
    left: int = 0
    

    def __call__(self, img):
        
        assert len(img.size)==2, "Input image must be a 2D tensor"
        
         # PIL crop expects (left, top, right, bottom)
        return img.crop((self.left, self.top,  img.width-self.left, img.height-self.top ))





def compute_label_distribution(dataset):
    """Compute the distribution of labels in a dataset."""
    label_counts = Counter()
    for _, label_index in dataset:
            class_name = dataset.classes[label_index]
            label_counts[class_name] += 1
    return dict(label_counts)



# Split a dataset into train, val, test


@dataclass
class select_samples_from_dataset:
    dataset: any  # torch Dataset
     # list of indices to select
    data_set_percentage: float  # percentage of dataset to select
    training_percentage: float = 0.7  # percentage of selected data to use for training
    testing_percentage: float = 0.15 # percentage of selected data to use for testing

       

    def get_samples(self):
        indices = torch.randint(0, len(self.dataset), (int(self.data_set_percentage * len(self.dataset)),)).tolist() 
        train_indices = indices[:int(len(indices)*self.training_percentage)]
        test_indices = indices[int(len(indices)*self.training_percentage):int(len(indices)*(self.training_percentage + self.testing_percentage))]
        val_indices = indices[int(len(indices)*(self.training_percentage + self.testing_percentage)):]

        selected_data = {
            'train': torch.utils.data.Subset(self.dataset, train_indices),
            'test': torch.utils.data.Subset(self.dataset, test_indices),
            'val': torch.utils.data.Subset(self.dataset, val_indices)
        }

        
        return selected_data
    

    # obtain mean and std from training dataset

class GetMeanStdTrainData:
    """Compute mean and std for a dataset."""

    def compute_mean_std(self, dataloader: DataLoader) -> Tuple[list, list]:
        """
        Args:
            dataloader: PyTorch DataLoader returning batches of images
                        Images can be RGB (3 channels) or Grayscale (1 channel)
                        Format can be (N,C,H,W) or (N,H,W,C)
        Returns:
            mean: list of channel means
            std: list of channel stds
        """

        mean = None
        std = None
        num_batches = len(dataloader)

        for images, _ in dataloader:
            if not isinstance(images, torch.Tensor) or images.ndim != 4:
                raise TypeError("Images should be 4D torch.Tensors (N,C,H,W) or (N,H,W,C).")

            # Handle N,H,W,C -> N,C,H,W
            if images.shape[1] not in [1, 3] and images.shape[3] in [1, 3]:
                images = images.permute(0, 3, 1, 2)

            channels = images.shape[1]

            if mean is None:
                mean = [0.0] * channels
                std = [0.0] * channels

            for i in range(channels):
                mean[i] += images[:, i, :, :].mean().item()
                std[i] += images[:, i, :, :].std().item()

        # Average over batches
        mean = [m / num_batches for m in mean]
        std = [s / num_batches for s in std]

        return mean, std
    
    def get_normalize_transform(self,mean:list,std:list) ->transforms.Compose:
        """Create a torchvision Normalize transform using the provided mean and std.

        Args:
            mean: list of channel means
            std: list of channel stds"""
        normalize_transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        return normalize_transform
    
    def __call__(self, dataloader: DataLoader,mean:list=None,std:list=None) ->transforms.Compose:
        """Compute mean and std from dataloader if not provided, and return Normalize transform."""
        if mean is None or std is None:
            mean, std = self.compute_mean_std(dataloader)

        
        return mean,std, self.get_normalize_transform(mean, std)
        
    

    