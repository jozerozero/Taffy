"""Classification with TaffyClassifier on a scikit-learn dataset (only the model weights are downloaded)."""
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from taffy import TaffyClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

clf = TaffyClassifier()  # paper protocol; downloads the weights on first use
clf.fit(X_train, y_train)  # stores the training rows as context, no gradient steps
proba = clf.predict_proba(X_test)
pred = clf.predict(X_test)

print(f"accuracy {accuracy_score(y_test, pred):.4f}, ROC AUC {roc_auc_score(y_test, proba[:, 1]):.4f}")
