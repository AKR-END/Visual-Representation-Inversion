# data_loader.py
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

class ImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf    = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tf(img)

class DataLoaderFactory:
    @staticmethod
    def get(paths, batch_size=32, num_workers=4):
        ds = ImageDataset(paths)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
