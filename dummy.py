# dummy.py: baseline, der altid gætter den hyppigste klasse, altså no diabetes (afsnit 5.4, tabel 5.6 og figur 5.3).
# Samme data, split og testsæt som diabetes.py. Dummyen kigger ikke på features, så log af BMI og skalering er ikke nødvendige.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, fbeta_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

diabetes = pd.read_csv("diabetes_dataset.csv")

X = diabetes.drop(columns=["Diabetes_012"])
y = diabetes["Diabetes_012"]

# Samme split som i diabetes.py, så testsættet er det samme
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# Fjern prædiabetes (1) fra træning og test
X_train, y_train = X_train[y_train != 1], y_train[y_train != 1]
X_test, y_test = X_test[y_test != 1], y_test[y_test != 1]

# Diabetes (2) hedder nu 1, fordi sklearn regner for klassen, der hedder 1
y_train, y_test = y_train.replace(2, 1), y_test.replace(2, 1)

# Dummyen lærer kun, hvilken klasse der er hyppigst i træningsdata, og gætter den for alle
dummy = DummyClassifier(strategy="constant", constant=1)
dummy.fit(X_train, y_train)
dummy_predictions = dummy.predict(X_test)

# Precision, recall, F1 og F2 for hver klasse (tabel 5.6). For de raske bytter vi 0 og 1, som i diabetes.py.
# Dummyen siger aldrig diabetes, så dens precision for diabetes er 0/0; zero_division=0 skriver den som 0.
for class_name, y_true, y_pred in [("Diabetes", y_test, dummy_predictions), ("No diabetes", 1 - y_test, 1 - dummy_predictions)]:
    print(
        f"Dummy test, {class_name}:",
        f"precision {precision_score(y_true, y_pred, zero_division=0):.3f}",
        f"recall {recall_score(y_true, y_pred):.3f}",
        f"F1 {f1_score(y_true, y_pred):.3f}",
        f"F2 {fbeta_score(y_true, y_pred, beta=2):.3f}",
    )

# Confusion matrix (figur 5.3)
ConfusionMatrixDisplay.from_predictions(y_test, dummy_predictions, display_labels=["No diabetes", "Diabetes"], cmap="Blues")
plt.title("Dummy classifier, test data")
plt.tight_layout()
plt.show()
