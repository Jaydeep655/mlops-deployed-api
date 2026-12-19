"""Train the attrition Random Forest (same setup as hr-attrition-predictor) and save the API's model bundle."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data.csv").drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])
y = df.pop("Attrition").map({"Yes": 1, "No": 0})
# A typical employee: used for any field the caller leaves out
defaults = {c: df[c].mode()[0] if df[c].dtype == object else int(df[c].median()) for c in df}
encoders = {}
for col in df.select_dtypes(include="object"):
    encoders[col] = LabelEncoder().fit(df[col])
    df[col] = encoders[col].transform(df[col])

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42
).fit(X_train, y_train)
preds = model.predict(X_test)
metrics = {
    "accuracy": round(accuracy_score(y_test, preds), 4),
    "roc_auc": round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4),
    "attrition_recall": round(recall_score(y_test, preds), 4),
}
joblib.dump({"model": model, "encoders": encoders, "columns": list(df.columns),
             "defaults": defaults, "metrics": metrics}, "attrition_model.joblib", compress=3)
print(metrics)
