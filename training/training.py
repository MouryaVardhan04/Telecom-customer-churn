import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
import pickle

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "dataset", "telecom_dataset.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "Model", "telecom_churn_rf_model.pkl")
METRICS_PATH = os.path.join(PROJECT_ROOT, "Model", "metrics.json")
CORR_PNG_PATH = os.path.join(PROJECT_ROOT, "Model", "correlation_matrix.png")
REPORT_TXT_PATH = os.path.join(PROJECT_ROOT, "Model", "classification_report.txt")

os.makedirs(os.path.join(PROJECT_ROOT, "Model"), exist_ok=True)

np.random.seed(42)
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

df = pd.read_csv(DATA_PATH)
target_col = "Churn"

# Encode categoricals (except target) with LabelEncoder to match training-time approach
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    if col != target_col:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# Encode target if needed
if df[target_col].dtype == "object":
    le_tgt = LabelEncoder()
    df[target_col] = le_tgt.fit_transform(df[target_col])
else:
    le_tgt = None

X = df.drop(columns=[target_col]).values
y = df[target_col].values

# Manual SMOTE-like oversampling for minority class (as in the original)
X_minority = X[y == 1]
if len(X_minority) > 5:
    n_samples = max(0, int(np.sum(y == 0) - np.sum(y == 1)))
    nn = NearestNeighbors(n_neighbors=5).fit(X_minority)
    synthetic_samples = []
    for _ in range(n_samples):
        i = np.random.randint(0, len(X_minority))
        x_i = X_minority[i]
        neighbors = nn.kneighbors([x_i], return_distance=False)
        neighbor = X_minority[np.random.choice(neighbors[0][1:])]
        diff = neighbor - x_i
        gap = np.random.rand()
        synthetic = x_i + gap * diff
        synthetic_samples.append(synthetic)
    if synthetic_samples:
        synthetic_samples = np.array(synthetic_samples)
        X = np.vstack((X, synthetic_samples))
        y = np.hstack((y, [1] * len(synthetic_samples)))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Reasonable defaults (can be tuned later)
final_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=4,
    random_state=42,
    n_jobs=-1,
)
final_model.fit(X_train, y_train)

y_pred = final_model.predict(X_test)
y_prob = final_model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
    "confusion_matrix": [[int(x) for x in row] for row in confusion_matrix(y_test, y_pred)],
}

with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

with open(REPORT_TXT_PATH, "w") as f:
    f.write(classification_report(y_test, y_pred))

# Save correlation matrix PNG for quick reference
df_corr = pd.read_csv(DATA_PATH).copy()
df_corr[target_col] = df_corr[target_col].astype(int) if df_corr[target_col].dtype != int else df_corr[target_col]
for col in df_corr.select_dtypes(include=['object']).columns:
    if col != target_col:
        df_corr[col] = df_corr[col].astype('category').cat.codes
plt.figure(figsize=(14, 12))
correlation_matrix = df_corr.corr()
sns.heatmap(correlation_matrix, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix of All Features')
plt.tight_layout()
plt.savefig(CORR_PNG_PATH)
plt.close()

# Persist model components together for inference simplicity
bundle = {
    "model": final_model,
    "scaler": scaler,
    "feature_names": df.drop(columns=[target_col]).columns.tolist(),
    "label_encoders": label_encoders,
    "target_encoder_present": le_tgt is not None,
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(bundle, f)

print("Saved model to:", MODEL_PATH)
print("Saved metrics to:", METRICS_PATH)
print("Saved correlation heatmap to:", CORR_PNG_PATH)