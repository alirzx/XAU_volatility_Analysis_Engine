from pathlib import Path

import joblib
from sklearn.preprocessing import StandardScaler


class FeatureScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, train_df):
        self.scaler.fit(train_df)

    def transform(self, df):
        return self.scaler.transform(df)

    def fit_transform(self, train_df):
        return self.scaler.fit_transform(train_df)

    def save(self, path: Path):
        joblib.dump(self.scaler, path)

    def load(self, path: Path):
        self.scaler = joblib.load(path)