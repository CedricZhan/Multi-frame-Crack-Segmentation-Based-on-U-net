import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 导入自定义模型
from model import UNet

# 设置设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 图像尺寸（需与训练时一致）
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

# 模型和图像路径
MODEL_PATH = "unet_model.pth"
IMAGE_PATH = "test_image.jpg"  # 测试图像路径
OUTPUT_PATH = "predicted_mask.jpg"  # 预测结果保存路径

def predict_image(image_path, model, device):
    """
    对单张图像进行分割预测
    """
    # 定义图像转换
    transform = A.Compose(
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
    
    # 读取和预处理图像
    image = np.array(Image.open(image_path).convert("RGB"))
    original_size = image.shape[:2]  # 保存原始尺寸
    transformed = transform(image=image)
    image = transformed["image"].unsqueeze(0).to(device)  # 添加批次维度
    
    # 模型预测
    model.eval()
    with torch.no_grad():
        output = model(image)
        pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        pred_mask = (pred_mask > 0.5).astype(np.uint8)  # 二值化
        
    # 调整回原始尺寸
    pred_mask = Image.fromarray(pred_mask * 255).resize(
        (original_size[1], original_size[0]), Image.NEAREST
    )
    pred_mask = np.array(pred_mask)
    
    return np.array(Image.open(image_path)), pred_mask

def main():
    # 初始化模型并加载权重
    model = UNet(n_channels=3, n_classes=1).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f"Loaded model from {MODEL_PATH}")
    
    # 进行预测
    image, pred_mask = predict_image(IMAGE_PATH, model, DEVICE)
    
    # 显示和保存结果
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(pred_mask, cmap="gray")
    plt.title("Predicted Mask")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH)
    print(f"Prediction saved to {OUTPUT_PATH}")
    plt.show()

if __name__ == "__main__":
    main()
