import os
import pickle
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from generator import BiosignalGenerator

class CardiacRiskFusionModel:
    """
    Handles feature scaling, training, evaluation, and serialization of
    the bio-signal fusion model.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        # Random Forest representing Ensemble Fusion
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        # Multi-layer Perceptron representing Deep Bio-signal Fusion Neural Network
        self.nn_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        self.feature_cols = ['hr', 'sdnn', 'rmssd', 'st_elevation', 'ptt', 'activity_index', 'spo2', 'temp']
        self.class_names = ['Normal', 'Arrhythmia', 'Myocardial Infarction', 'Hypoxia', 'Exercise', 'Stress']

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits data into train/test and applies scaling.
        """
        X = df[self.feature_cols].values
        y = df['label'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_and_evaluate(self, num_samples_per_class: int = 150):
        """
        Generates synthetic data, trains classifiers, and prints performance summaries.
        """
        # 1. Generate data
        generator = BiosignalGenerator()
        df = generator.generate_dataset(num_samples_per_class=num_samples_per_class, window_duration=10)
        
        # Save dataset to CSV for analysis
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/synthetic_cardiac_features.csv", index=False)
        print("\nDataset successfully generated and saved to 'data/synthetic_cardiac_features.csv'.")
        print(f"Total samples: {len(df)}")
        print(df['label_name'].value_counts())
        
        # 2. Split and Scale
        X_train, X_test, y_train, y_test = self.prepare_data(df)
        
        # 3. Train Random Forest
        print("\n--- Training Random Forest (Ensemble Feature Fusion) ---")
        self.rf_model.fit(X_train, y_train)
        rf_preds = self.rf_model.predict(X_test)
        rf_acc = accuracy_score(y_test, rf_preds)
        print(f"Random Forest Accuracy: {rf_acc:.4f}")
        print("\nClassification Report (Random Forest):")
        print(classification_report(y_test, rf_preds, target_names=self.class_names))
        
        # Calculate feature importances
        importances = self.rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        print("Feature Importances (How the model fuses biological channels):")
        for f in range(X_train.shape[1]):
            print(f"{f + 1}. {self.feature_cols[indices[f]]:<18}: {importances[indices[f]]:.4f}")

        # 4. Train Neural Network (MLP)
        print("\n--- Training Deep Neural Network Fusion (MLP) ---")
        self.nn_model.fit(X_train, y_train)
        nn_preds = self.nn_model.predict(X_test)
        nn_acc = accuracy_score(y_test, nn_preds)
        print(f"Neural Network Accuracy: {nn_acc:.4f}")
        print("\nClassification Report (Neural Network):")
        print(classification_report(y_test, nn_preds, target_names=self.class_names))
        
        # Save models
        os.makedirs("models", exist_ok=True)
        with open("models/scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)
        with open("models/rf_model.pkl", "wb") as f:
            pickle.dump(self.rf_model, f)
        with open("models/nn_model.pkl", "wb") as f:
            pickle.dump(self.nn_model, f)
            
        print("\nScaler and models saved successfully inside 'models/' directory.")
        
        self.verify_fusion_logic()

    def verify_fusion_logic(self):
        """
        Manually tests the model on boundary case inputs to verify feature fusion logic works.
        """
        print("\n--- Verifying AI Multi-Sensor Fusion Logic on Edge Cases ---")
        
        # Example test inputs:
        # Features: [hr, sdnn, rmssd, st_elevation, ptt, activity_index, spo2, temp]
        test_cases = {
            "Resting Normal": [72.0, 32.0, 28.0, 0.0, 240.0, 0.04, 98.5, 36.6],
            "Atrial Fibrillation (High HRV, No Activity)": [98.0, 110.0, 115.0, 0.02, 230.0, 0.05, 97.0, 36.5],
            "Heart Attack (Tachycardia, Low HRV, ST Elevation, Rest)": [108.0, 8.0, 7.0, 0.28, 220.0, 0.03, 93.5, 37.2],
            "Severe Hypoxia / Lung Collapse (Low SpO2, Rest)": [85.0, 33.0, 29.0, 0.01, 235.0, 0.04, 82.0, 36.2],
            "Vigorous Physical Exercise (High HR, Low HRV, High ACC, High Temp)": [148.0, 8.0, 6.0, 0.01, 160.0, 1.35, 99.0, 37.5],
            "Acute Panic Attack / Stress (High HR, low HRV, low ACC, normal SpO2)": [112.0, 16.0, 14.0, 0.01, 175.0, 0.09, 97.5, 36.9]
        }
        
        for name, features in test_cases.items():
            features_scaled = self.scaler.transform([features])
            pred_idx_rf = self.rf_model.predict(features_scaled)[0]
            pred_idx_nn = self.nn_model.predict(features_scaled)[0]
            
            probs_rf = self.rf_model.predict_proba(features_scaled)[0]
            confidence = probs_rf[pred_idx_rf] * 100
            
            print(f"\nScenario: {name}")
            print(f"  Inputs -> HR: {features[0]} bpm | HRV_SDNN: {features[1]}ms | ST: {features[3]}V | PTT: {features[4]}ms | ACC: {features[5]}g | SpO2: {features[6]}% | Temp: {features[7]}°C")
            print(f"  RF Prediction: {self.class_names[pred_idx_rf]} ({confidence:.1f}% confidence)")
            print(f"  NN Prediction: {self.class_names[pred_idx_nn]}")

if __name__ == "__main__":
    model = CardiacRiskFusionModel()
    model.train_and_evaluate(num_samples_per_class=150)
