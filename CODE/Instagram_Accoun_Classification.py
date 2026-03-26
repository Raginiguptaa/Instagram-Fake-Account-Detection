import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay

data = pd.read_csv(r'C:\Users\guptapackaging\Desktop\RAGINI_WORK\PROJECT\Instagram_Fake_Account_Detection\DATASET\train.csv')

data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("#", "")

print("Columns:\n", data.columns)
print("\nFirst 5 rows:\n", data.head())

print("\nMissing Values:\n", data.isnull().sum())

print("\nData Description:\n", data.describe())

sns.countplot(x='fake', data=data)
plt.title("Distribution of Fake vs Genuine Accounts")
plt.xticks(ticks=[0, 1], labels=['Genuine', 'Fake'])
plt.xlabel("Account Type")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\countplot.PNG')
plt.show()

correlation = data.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\correlation_heatmap.PNG')
plt.show()

sns.barplot(x='fake', y='profile_pic', data=data)
plt.title("Profile Picture Presence in Fake vs Genuine Accounts")
plt.xticks(ticks=[0, 1], labels=['Genuine', 'Fake'])
plt.xlabel("Account Type")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\profile_pic_barplot.PNG')
plt.show()

sns.boxplot(x='fake', y='followers', data=data)
plt.title("Followers Count in Fake vs Genuine Accounts")
plt.xticks(ticks=[0, 1], labels=['Genuine', 'Fake'])
plt.xlabel("Account Type")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\followers_boxplot.PNG')
plt.show()

sns.boxplot(x='fake', y='follows', data=data)
plt.title("Following Count in Fake vs Genuine Accounts")
plt.xticks(ticks=[0, 1], labels=['Genuine', 'Fake'])
plt.xlabel("Account Type")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\follows_boxplot.PNG')

plt.show()

sns.boxplot(x='fake', y='posts', data=data)
plt.title("Posts Count in Fake vs Genuine Accounts")
plt.xticks(ticks=[0, 1], labels=['Genuine', 'Fake'])
plt.xlabel("Account Type")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\posts_boxplot.PNG')
plt.show()

scaler = StandardScaler()

X = data.drop('fake', axis=1)
y = data['fake']

scaled_features = scaler.fit_transform(X)

scaled_data = pd.DataFrame(scaled_features, columns=X.columns)
scaled_data['fake'] = y.values

X = scaled_data.drop('fake', axis=1)
y = scaled_data['fake']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Feature Importances")
sns.barplot(y=X.columns[indices], x=importances[indices])
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\feature_importance.PNG')
plt.show()

y_pred = model.predict(X_test)

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=['Genuine', 'Fake'],
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.savefig('C:\\Users\\guptapackaging\\Desktop\\RAGINI_WORK\\PROJECT\\Instagram_Fake_Account_Detection\\OUTPUTS\\matrix.PNG')
plt.show()

y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))