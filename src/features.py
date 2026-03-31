import numpy as np

def extract_features(mask):
    """Извлекает геометрические признаки из бинарной маски."""
    # Убедимся, что mask 2D
    if mask.ndim > 2:
        mask = mask[:, :, 0]
    
    mask_bin = (mask > 0.5).astype(np.uint8)
    
    H, W = mask.shape
    area_ratio = np.sum(mask_bin) / (H * W)
    
    rows = np.any(mask_bin, axis=1)
    cols = np.any(mask_bin, axis=0)
    if np.any(rows) and np.any(cols):
        y1, y2 = np.where(rows)[0][[0, -1]]
        x1, x2 = np.where(cols)[0][[0, -1]]
        width = x2 - x1
        height = y2 - y1
    else:
        width = 0
        height = 0
    aspect_ratio = width / (height + 1e-6)
    
    # Временно отключаем текстурные признаки (заглушки)
    contrast = energy = homogeneity = 0.0
    
    return {
        'area_ratio': float(area_ratio),
        'width': int(width),
        'height': int(height),
        'aspect_ratio': float(aspect_ratio),
        'contrast': float(contrast),
        'energy': float(energy),
        'homogeneity': float(homogeneity)
    }
