import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

# 导入自定义模块
from model import UNet
from dataset import SegmentationDataset
from utils import train_fn, val_fn

# 设置随机种子，确保结果可复现
torch.manual_seed(42)

# 超参数设置
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
NUM_EPOCHS = 20
NUM_WORKERS = 2
IMAGE_HEIGHT = 256  # 图像高度
IMAGE_WIDTH = 256   # 图像宽度
PIN_MEMORY = True
LOAD_MODEL = False
TRAIN_IMG_DIR = "data/train/images/"  # 训练图像目录
TRAIN_MASK_DIR = "data/train/masks/"  # 训练掩码目录
VAL_IMG_DIR = "data/val/images/"      # 验证图像目录
VAL_MASK_DIR = "data/val/masks/"      # 验证掩码目录
MODEL_SAVE_PATH = "unet_model.pth"    # 模型保存路径

def main():
    # 定义数据增强和转换
    train_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    val_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    # 初始化数据集和数据加载器
    train_dataset = SegmentationDataset(
        image_dir=TRAIN_IMG_DIR,
        mask_dir=TRAIN_MASK_DIR,
        transform=train_transform,
    )

    val_dataset = SegmentationDataset(
        image_dir=VAL_IMG_DIR,
        mask_dir=VAL_MASK_DIR,
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=False,
    )

    # 初始化模型、损失函数和优化器
    model = UNet(n_channels=3, n_classes=1).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类问题
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 如果需要加载已保存的模型
    if LOAD_MODEL and os.path.exists(MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(MODEL_SAVE_PATH))
        print(f"Loaded model from {MODEL_SAVE_PATH}")

    # 记录训练过程中的指标
    train_losses = []
    train_ious = []
    val_losses = []
    val_ious = []

    # 开始训练
    print(f"Starting training on {DEVICE}...")
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        # 训练
        train_loss, train_iou = train_fn(train_loader, model, optimizer, loss_fn, DEVICE)
        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        
        # 验证
        val_loss, val_iou = val_fn(val_loader, model, loss_fn, DEVICE)
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        
        # 保存指标
        train_losses.append(train_loss)
        train_ious.append(train_iou)
        val_losses.append(val_loss)
        val_ious.append(val_iou)

    # 保存最终模型
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    # 绘制训练过程中的损失和IoU曲线
    plt.figure(figsize=(12, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.legend()
    
    # IoU曲线
    plt.subplot(1, 2, 2)
    plt.plot(train_ious, label='Train IoU')
    plt.plot(val_ious, label='Val IoU')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.title('IoU Curve')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_metrics.png')
    print("Training metrics plot saved as 'training_metrics.png'")

if __name__ == "__main__":
    main()
