# Wound Analysis Prototype

[![CI](https://github.com/vnignatenkova/wound_analysis_prototype/actions/workflows/ci.yml/badge.svg)](https://github.com/vnignatenkova/wound_analysis_prototype/actions/workflows/ci.yml)

Прототип системы автоматизированного анализа изображений ран.  
Выполняет сегментацию (U‑Net), извлечение признаков и классификацию (Random Forest).

## Возможности

- Загрузка изображений в форматах JPG, PNG
- Предобработка (нормализация, ресайз до 256×256)
- Сегментация области раны с помощью U‑Net
- Извлечение геометрических признаков (площадь, размеры, соотношение сторон)
- Формирование отчёта в JSON и TXT
- CI/CD (GitHub Actions) – автоматическая проверка кода

## Установка

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/vnignatenkova/wound_analysis_prototype.git
   cd wound_analysis_prototype
