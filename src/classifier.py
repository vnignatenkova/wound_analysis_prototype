import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_classifier(features_list, labels):
    X = np.array(features_list)
    y = np.array(labels)
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X, y)
    return clf

def save_classifier(clf, path):
    joblib.dump(clf, path)

def load_classifier(path):
    return joblib.load(path)
