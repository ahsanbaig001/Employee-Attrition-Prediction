import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, roc_curve, auc
from matplotlib import pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

data = pd.read_csv('Employee-Attrition.csv')
# print(data.info())
# print(data.isnull().sum())

data.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis='columns', inplace=True)

cattogoriacal_columns = []
for column in data.columns:
    if data[column].dtype == object and len(data[column].unique()) <= 50:
        cattogoriacal_columns.append(column)
       
data['Attrition'] = data.Attrition.astype('category').cat.codes
cattogoriacal_columns.remove('Attrition')

le = LabelEncoder()
for  column in cattogoriacal_columns:
    data[column] = le.fit_transform(data[column])
    
X = data.drop('Attrition', axis='columns')
y = data['Attrition']

smt = SMOTE(random_state=42)
X_sam, y_sam = smt.fit_resample(X, y)

rus = RandomUnderSampler()
X_resapled, y_resampled= rus.fit_resample(X_sam, y_sam)
X_train,X_test, y_train, y_test = train_test_split(X_resapled, y_resampled, test_size=0.2, random_state=42)

models = ({
    'Logistic Regression': LogisticRegression(max_iter=5000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=None),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    
})

for name, model in models.items():
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print(f'{name} - accuracy score: {accuracy_score(y_test, y_pred)}')
    print(f'{name} - classification report: {classification_report(y_test, y_pred)}')
    print(f'{name} - confusion matrix: {confusion_matrix(y_test, y_pred)}')
    print(f'{name} - f1 score: {f1_score(y_test, y_pred)}')
    
    

accuracies = {
    'Random Forest': 0.9291,
    'Logistic Regression': 0.77, #87  #88
    'XGBoost': 0.92
}


importa = model.feature_importances_
feature=X.columns


y_probs = model.predict_proba(X_test)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_probs)

plt.plot(fpr, tpr)
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.grid()
    
plt.figure(figsize=(12, 7))
plt.barh( feature,importa)
# plt.bar(accuracies.keys(), accuracies.values())
plt.show()







 