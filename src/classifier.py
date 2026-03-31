"""
Модуль обучения и использования классификатора Random Forest.
"""

from typing import List, Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib


def train_classifier(features_list: List[dict], labels: List[int]) -> RandomForestClassifier:
    """
    Обучает Random Forest на списке признаков.

    Args:
        features_list (list[dict]): список словарей с признаками.
        labels (list[int]): список меток классов.

    Returns:
        RandomForestClassifier: обученная модель.
    """
    X = np.array([[v for v in f.values()] for f in features_list])
    y = np.array(labels)
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X, y)
    return clf


def save_classifier(clf: RandomForestClassifier, path: str) -> None:
    """Сохраняет классификатор в файл."""
    joblib.dump(clf, path)


def load_classifier(path: str) -> RandomForestClassifier:
    """Загружает классификатор из файла."""
    return joblib.load(path)
