import torch
import torch.nn.functional as F
from tqdm import tqdm

def iou_score(pred, target, smooth=1e-6):
    """
    计算交并比(IoU)
    """
    pred = torch.sigmoid(pred) if pred.shape[1] == 1 else F.softmax(pred, dim=1)
    pred = (pred > 0.5).float() if pred.shape[1] == 1 else torch.argmax(pred, dim=1).float()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    return (intersection + smooth) / (union + smooth)

def dice_score(pred, target, smooth=1e-6):
    """
    计算Dice系数
    """
    pred = torch.sigmoid(pred) if pred.shape[1] == 1 else F.softmax(pred, dim=1)
    pred = (pred > 0.5).float() if pred.shape[1] == 1 else torch.argmax(pred, dim=1).float()
    
    intersection = (pred * target).sum()
    
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def train_fn(loader, model, optimizer, loss_fn, device):
    """
    训练模型的一个epoch
    """
    loop = tqdm(loader)
    model.train()
    
    total_loss = 0.0
    total_iou = 0.0
    
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device)
        targets = targets.float().unsqueeze(1).to(device)  # 确保目标的形状正确
        
        # 前向传播
        predictions = model(data)
        loss = loss_fn(predictions, targets)
        
        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算指标
        iou = iou_score(predictions, targets)
        total_loss += loss.item()
        total_iou += iou.item()
        
        # 更新进度条
        loop.set_postfix(loss=loss.item(), iou=iou.item())
    
    avg_loss = total_loss / len(loader)
    avg_iou = total_iou / len(loader)
    
    return avg_loss, avg_iou

def val_fn(loader, model, loss_fn, device):
    """
    在验证集上评估模型
    """
    loop = tqdm(loader)
    model.eval()
    
    total_loss = 0.0
    total_iou = 0.0
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            data = data.to(device)
            targets = targets.float().unsqueeze(1).to(device)
            
            predictions = model(data)
            loss = loss_fn(predictions, targets)
            
            iou = iou_score(predictions, targets)
            total_loss += loss.item()
            total_iou += iou.item()
            
            loop.set_postfix(loss=loss.item(), iou=iou.item())
    
    avg_loss = total_loss / len(loader)
    avg_iou = total_iou / len(loader)
    
    model.train()  # 回到训练模式
    
    return avg_loss, avg_iou
