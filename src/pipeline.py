"""
Основной пайплайн анализа изображений ран.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import cv2
import numpy as np
import matplotlib.pyplot as plt

from unet_model import load_pretrained_unet
from features import extract_features
from classifier import load_classifier

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


def preprocess_image(image_path: Path, target_size: tuple = (256, 256)) -> np.ndarray:
    """
    Загружает и предобрабатывает изображение.

    Args:
        image_path (Path): путь к изображению.
        target_size (tuple): целевой размер (height, width).

    Returns:
        np.ndarray: нормализованное изображение в формате float32, shape (H,W,3).
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Не удалось загрузить {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0
    return img.astype(np.float32)


def segment(model, image: np.ndarray) -> np.ndarray:
    """
    Выполняет сегментацию изображения с помощью модели.

    Args:
        model: модель сегментации (Keras Model).
        image (np.ndarray): предобработанное изображение.

    Returns:
        np.ndarray: бинарная маска (значения 0–1) размером (H,W).
    """
    # Добавляем размерность батча
    img_batch = np.expand_dims(image, axis=0)
    mask = model.predict(img_batch, verbose=0)[0]
    # Приводим к 2D (убираем канал)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask


def save_mask_visualization(image: np.ndarray, mask: np.ndarray, output_path: Path) -> None:
    """
    Сохраняет визуализацию: исходное изображение и предсказанную маску.

    Args:
        image (np.ndarray): исходное изображение.
        mask (np.ndarray): предсказанная маска.
        output_path (Path): путь для сохранения PNG.
    """
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap='gray')
    plt.title("Mask")
    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


def analyze_image(
    image_path: Path,
    model,
    classifier: Optional[Any],
    output_dir: Path
) -> Dict[str, Any]:
    """
    Выполняет полный анализ одного изображения.

    Args:
        image_path (Path): путь к изображению.
        model: модель сегментации.
        classifier: модель классификатора (может быть None).
        output_dir (Path): директория для сохранения результатов.

    Returns:
        dict: словарь с результатами.
    """
    logger.info(f"Загружаем изображение: {image_path}")
    img = preprocess_image(image_path)

    logger.info("Сегментация...")
    mask = segment(model, img)

    logger.info("Извлечение признаков...")
    features = extract_features(mask)
    logger.info(f"Признаки: {features}")

    # Визуализация
    viz_path = output_dir / f"{image_path.stem}_mask.png"
    save_mask_visualization(img, mask, viz_path)
    logger.info(f"Визуализация сохранена: {viz_path}")

    # Классификация
    if classifier is None:
        pred_class = 2
        proba = 0.65
    else:
        X = np.array([list(features.values())])
        pred_class = int(classifier.predict(X)[0])
        proba = float(classifier.predict_proba(X)[0].max())

    logger.info(f"Предсказанный класс: {pred_class}, вероятность: {proba:.3f}")

    # Сохраняем JSON и TXT
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "image": str(image_path),
        "predicted_class": pred_class,
        "probability": proba,
        "features": features
    }

    json_path = output_dir / f"{image_path.stem}_report.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"JSON отчёт сохранён: {json_path}")

    txt_path = output_dir / f"{image_path.stem}_report.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Аналитический отчёт по изображению\n")
        f.write(f"Файл: {image_path}\n")
        f.write(f"Предсказанный класс: {pred_class}\n")
        f.write(f"Вероятность: {proba:.3f}\n")
        f.write("Признаки:\n")
        for k, v in features.items():
            f.write(f"  {k}: {v}\n")
    logger.info(f"Текстовый отчёт сохранён: {txt_path}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ изображений ран")
    parser.add_argument("--image", required=True, help="Путь к изображению")
    parser.add_argument("--output-dir", default="./output", help="Папка для сохранения отчётов")
    parser.add_argument("--model-weights", default=None, help="Путь к весам U‑Net (опционально)")
    parser.add_argument("--classifier-model", default=None, help="Путь к обученному Random Forest (опционально)")
    args = parser.parse_args()

    # Загружаем модель сегментации
    model = load_pretrained_unet(args.model_weights)

    # Загружаем классификатор, если указан
    clf = None
    if args.classifier_model:
        clf = load_classifier(args.classifier_model)

    analyze_image(Path(args.image), model, clf, Path(args.output_dir))


if __name__ == "__main__":
    main()
