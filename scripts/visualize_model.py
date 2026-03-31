#!/usr/bin/env python3
"""
Скрипт для вывода summary и построения графа архитектуры U‑Net.
"""

import sys
from pathlib import Path
# Добавляем корень проекта в путь
sys.path.append(str(Path(__file__).parent.parent))

from src.unet_model import build_unet
from tensorflow.keras.utils import plot_model

def main():
    model = build_unet()
    print("=== Model Summary ===")
    model.summary()

    # Сохраняем граф
    output_path = Path("unet_architecture.png")
    plot_model(model, to_file=str(output_path), show_shapes=True, show_layer_names=True)
    print(f"Граф архитектуры сохранён в {output_path}")

if __name__ == "__main__":
    main()
