import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb

# Load and preprocess data
file_path = '/path/to/Saeed.CovidGame.xlsx'
data = pd.read_excel(file_path)
data['status_numeric'] = data['status'].apply(lambda x: 1 if x == 'infected' else 0)
data['age_fever_interaction'] = data['age'] * data['fever']
data['high_fever'] = (data['fever'] > 100).astype(int)
data['senior'] = (data['age'] > 60).astype(int)
data_encoded = pd.get_dummies(data[['age', 'gender', 'income.group', 'asthma', 'fever', 
                                    'age_fever_interaction', 'high_fever', 'senior']], drop_first=True)

X = data_encoded
y = data['status_numeric']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', random_state=42),
    "LightGBM": lgb.LGBMClassifier(objective='binary', random_state=42)
}

# Train and evaluate each model
results = {}
for model_name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)
    results[model_name] = {
        "accuracy": accuracy,
        "classification_report": report
    }

# Print results
for model_name, result in results.items():
    print(f"{model_name} Accuracy: {result['accuracy']}")
    print(f"{model_name} Classification Report:\n", result['classification_report'])

