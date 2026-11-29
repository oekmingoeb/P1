import time

import pandas as pd
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    cross_val_predict,
    train_test_split,
    cross_val_score,
    KFold,
)
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import fbeta_score, make_scorer

RUN_SEARCH = False  # True: søg hyperparametre og tærskler forfra (ca. 22 min). False: brug det, søgningen fandt 24. nov. 2026
RUN_TEST = True  # Sæt til True allersidst, én gang: viser testtal og grafer


diabetes = pd.read_csv("diabetes_dataset.csv")

num_features = diabetes.select_dtypes(include=[np.number]).columns


X = diabetes.drop(columns=["Diabetes_012"])
# Clean up code
y = diabetes["Diabetes_012"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# Fjern prædiabetes (1) fra træning og test
X_train, y_train = X_train[y_train != 1], y_train[y_train != 1]
X_test, y_test = X_test[y_test != 1], y_test[y_test != 1]

# Diabetes (2) hedder nu 1, fordi sklearn regner for klassen, der hedder 1
y_train, y_test = y_train.replace(2, 1), y_test.replace(2, 1)


scaler = RobustScaler()


cols_to_scale = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']

# Kopier data, så X_train og X_test ikke ændres. Tag så log af BMI, så den lange hale
# mod høje værdier bliver kortere (afsnit 4.3.4). log1p betyder log(1 + BMI)
X_train_p, X_test_p = X_train.copy(), X_test.copy()
X_train_p["BMI"] = np.log1p(X_train_p["BMI"])
X_test_p["BMI"] = np.log1p(X_test_p["BMI"])

# Tilpas scaleren på træningsdata og transformer dem
X_train_p[cols_to_scale] = scaler.fit_transform(X_train_p[cols_to_scale])
X_test_p[cols_to_scale] = scaler.transform(X_test_p[cols_to_scale])

validation = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
f2_diabetes = make_scorer(fbeta_score, beta=2)  # F2 for diabetes: recall vægter dobbelt så meget som precision

# De tre modeller, før søgningen har valgt deres hyperparametre
models = {
    "knn": KNeighborsClassifier(),
    "logreg": LogisticRegression(max_iter=1000),
    "rf": RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=42),
}

# De værdier, søgningen må vælge imellem (samme som jeres tidligere RandomizedSearchCV, kodeliste 4.2).
# "estimator__" foran navnet betyder: parameteren hører til modellen inde i TunedThresholdClassifierCV.
parameter_options = {
    "knn": {
        "estimator__n_neighbors": [3, 5, 7, 9, 11, 15, 19, 21],
        "estimator__weights": ["uniform", "distance"],
        "estimator__p": [1, 2],
    },
    "logreg": {
        "estimator__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        "estimator__class_weight": [None, "balanced"],
    },
    "rf": {
        "estimator__n_estimators": [100, 150, 200, 250, 300],
        "estimator__max_depth": [None, 15, 20, 30, 40, 50],
        "estimator__min_samples_leaf": [10, 20, 30, 40, 50],
    },
}

if RUN_SEARCH:
    model = {}
    model_thresholds = {}
    model_crossval_predictions = {}

    # For hver model: prøv 8 tilfældige kombinationer af hyperparametre.
    # Hver kombination får sin egen bedste tærskel, og kombinationerne sammenlignes på F2 for diabetes ved den tærskel.
    # Hyperparametre og tærskel findes altså i samme søgning. Tager ca. 22 min.
    for model_name in models:

        model_with_threshold = TunedThresholdClassifierCV(models[model_name], cv=validation, scoring=f2_diabetes)
        search = RandomizedSearchCV(
            model_with_threshold,
            parameter_options[model_name],
            n_iter=8,
            scoring=f2_diabetes,
            cv=validation,
            n_jobs=-1,
            random_state=42,
        )
        start = time.perf_counter()
        search.fit(X_train_p, y_train)
        seconds = time.perf_counter() - start  # hele søgningens tid (tabel 5.1-5.3)
        best = search.best_estimator_  # den bedste kombination, trænet på alle træningsdata

        print(f"{model_name}: {search.best_params_}  CV F2 (diabetes) = {search.best_score_:.3f}  time {seconds:.0f} s")
        model[model_name] = best.estimator_
        model_thresholds[model_name] = best.best_threshold_
        model_crossval_predictions[model_name] = cross_val_predict(best, X_train_p, y_train, cv=validation, n_jobs=-1)

    knn_crossval = model_crossval_predictions["knn"]
    logreg_crossval = model_crossval_predictions["logreg"]
    rf_crossval = model_crossval_predictions["rf"]

    # Precision, recall, F1 og F2 er alle for diabetes-klassen (tabel 5.4)
    P_knn = precision_score(y_train, knn_crossval)
    F1_knn = f1_score(y_train, knn_crossval)
    F2_knn = fbeta_score(y_train, knn_crossval, beta=2)
    R_knn = recall_score(y_train, knn_crossval)

    print("KNN Threshold:", model_thresholds["knn"])
    print("KNN Precision (diabetes):", P_knn)
    print("KNN Recall (diabetes):", R_knn)
    print("KNN F1 Score (diabetes):", F1_knn)
    print("KNN F2 Score (diabetes):", F2_knn)

    P_logreg = precision_score(y_train, logreg_crossval)
    F1_logreg = f1_score(y_train, logreg_crossval)
    F2_logreg = fbeta_score(y_train, logreg_crossval, beta=2)
    R_logreg = recall_score(y_train, logreg_crossval)

    print("Logistic Regression Threshold:", model_thresholds["logreg"])
    print("Logistic Regression Precision (diabetes):", P_logreg)
    print("Logistic Regression Recall (diabetes):", R_logreg)
    print("Logistic Regression F1 Score (diabetes):", F1_logreg)
    print("Logistic Regression F2 Score (diabetes):", F2_logreg)

    P_rf = precision_score(y_train, rf_crossval)
    F1_rf = f1_score(y_train, rf_crossval)
    F2_rf = fbeta_score(y_train, rf_crossval, beta=2)
    R_rf = recall_score(y_train, rf_crossval)

    print("Random Forest Threshold:", model_thresholds["rf"])
    print("Random Forest Precision (diabetes):", P_rf)
    print("Random Forest Recall (diabetes):", R_rf)
    print("Random Forest F1 Score (diabetes):", F1_rf)
    print("Random Forest F2 Score (diabetes):", F2_rf)
else:
    # Værdierne, søgningen ovenfor fandt 24. nov. 2026, for den endelige model (logistisk regression)
    model = {"logreg": LogisticRegression(C=100, class_weight="balanced", max_iter=1000).fit(X_train_p, y_train)}
    model_thresholds = {"logreg": 0.4134993956476529}

if RUN_TEST:
    # Logistisk regression på testdata ved den tunede tærskel
    test_probabilities = model["logreg"].predict_proba(X_test_p)[:, 1]
    test_predictions = (test_probabilities >= model_thresholds["logreg"]).astype(int)

    # Baseline: en dummy, der altid gætter den hyppigste klasse, altså no diabetes (afsnit 5.4)
    dummy_predictions = DummyClassifier(strategy="most_frequent").fit(X_train_p, y_train).predict(X_test_p)

    # Precision, recall, F1 og F2 for hver klasse (tabel 5.5 og 5.6).
    # sklearn regner altid for klassen, der hedder 1. Diabetes hedder 1, så det første par i listen er for diabetes.
    # For de raske bytter vi 0 og 1 (1 - 0 = 1 og 1 - 1 = 0), så de raske hedder 1, og sklearn regner for dem.
    # Dummyen siger aldrig diabetes, så dens precision for diabetes er 0/0; zero_division=0 skriver den som 0.
    for name, predictions in [("Logistic Regression", test_predictions), ("Dummy", dummy_predictions)]:
        for class_name, y_true, y_pred in [("Diabetes", y_test, predictions), ("No diabetes", 1 - y_test, 1 - predictions)]:
            print(
                f"{name} test, {class_name}:",
                f"precision {precision_score(y_true, y_pred, zero_division=0):.3f}",
                f"recall {recall_score(y_true, y_pred):.3f}",
                f"F1 {f1_score(y_true, y_pred):.3f}",
                f"F2 {fbeta_score(y_true, y_pred, beta=2):.3f}",
            )

    # Logistisk regression: confusion matrix ved den tunede tærskel (figur 5.1), ROC-kurve (figur 5.2) og PR-kurve
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, test_predictions, display_labels=["No diabetes", "Diabetes"], cmap="Blues", ax=axes[0])
    RocCurveDisplay.from_predictions(y_test, test_probabilities, name="Logistic Regression", plot_chance_level=True, ax=axes[1])
    PrecisionRecallDisplay.from_predictions(y_test, test_probabilities, name="Logistic Regression", plot_chance_level=True, ax=axes[2])
    fig.suptitle("Logistic Regression, test data")

    # Dummy: confusion matrix (figur 5.3)
    ConfusionMatrixDisplay.from_predictions(y_test, dummy_predictions, display_labels=["No diabetes", "Diabetes"], cmap="Blues")
    plt.title("Dummy classifier, test data")
    plt.tight_layout()
    plt.show()
