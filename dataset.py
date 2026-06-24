import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data import get_worker_info
from torchvision import transforms
from torchvision.transforms import InterpolationMode

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir):

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = os.listdir(image_dir)

        self.img_transform = transforms.Compose([
            transforms.Resize((384,256),
            interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor()
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((384,256),
            interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self,index):

        # worker = get_worker_info()
        # if worker is not None:
        #     print(f"Worker {worker.id} processing index {index}")
        # else:
        #     print("Main process loading data")

        img_name = self.images[index]
        img_path = os.path.join(self.image_dir,img_name)

        base_name = os.path.splitext(img_name)[0]
        mask_name = base_name + "_mask.gif"
        mask_path = os.path.join(self.mask_dir,mask_name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.img_transform(image)
        mask = self.mask_transform(mask)
        mask = (mask > 0).float() # type: ignore # sometimes masks produce values like: 0, 0.0039, 0.0078,... This prevents metric distortion.

        return image,mask


def create_dataloaders(image_dir,mask_dir,batch_size,num_workers):

    train_dataset = SegmentationDataset(image_dir,mask_dir)

    total_size = len(train_dataset)
    test_size = val_size = int(0.10 * total_size)
    train_size = total_size - (test_size+ val_size)

    train_ds, val_ds, test_ds = random_split(
        train_dataset,
        [train_size,val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers = num_workers,    # num_workers = CPU_cores // 2  ==> use this to find os.cpu_count() in my pc has 8 cores and 16 logical processor so you can choose asper
        pin_memory=False ,     # faster GPU transfer from RAM  # Disk → CPU RAM → Pinned Memory → GPU VRAM
        persistent_workers=True # Keep workers alive # True --> Workers start once → reused every epoch, False --> Epoch start → create workers , Epoch end → destroy workers, Next epoch → recreate workers
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers = num_workers,
        pin_memory=False,
        persistent_workers=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers = num_workers,
        pin_memory=False,
        persistent_workers=True
    )


    return train_loader,val_loader, test_loader










# # ===========================================
# # Image resize in PIL 
# # ===========================================
# from PIL import Image
# img = Image.open("sample.png")
# # img = img.resize((32, 32))
# img = img.resize((32, 32), Image.Resampling.LANCZOS)  # Image.Resampling.NEAREST, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS

# # =================================================================
# # Both produce a 32×32 image, but OpenCV works directly with NumPy arrays, 
# # while Pillow returns a PIL.Image object (convert back using np.array(img) if needed).
# # =================================================================
# from PIL import Image
# import numpy as np
# img_np = np.random.randint(0, 256, (100, 200, 3), dtype=np.uint8)
# img_pil = Image.fromarray(img_np)
# img_pil = img_pil.resize((32, 32))
# img_np_resized = np.array(img_pil)
# print(img_np_resized.shape)


# # =================================================================
# # preserving the aspect ratios
# # =================================================================

# from PIL import Image

# def resize_with_padding(img, target_size=(32, 32)):
#     # Preserve aspect ratio
#     img.thumbnail(target_size, Image.Resampling.LANCZOS)    
#     # Create black canvas
#     canvas = Image.new("RGB", target_size, (0, 0, 0))   
#     # Center the image
#     x = (target_size[0] - img.width) // 2
#     y = (target_size[1] - img.height) // 2  
#     canvas.paste(img, (x, y))   
#     return canvas

# img = Image.open("sample.png")
# img = resize_with_padding(img, (32, 32))
# img.save("output.png")