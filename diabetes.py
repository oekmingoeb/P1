# diabetes.py: søger hyperparametre og tærskler for kNN, logistisk regression og random forest med F2 for diabetes
# (afsnit 5.1-5.2) og tester den endelige model (afsnit 5.3). Dummyen ligger i dummy.py, feature selection i forward.py.

# Python version: 3.11.16
# scikit-learn version: 1.9.0
# random seed: 42


import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler

RUN_SEARCH = False  # True: søg hyperparametre og tærskler forfra (ca. 28 min). False: brug det, søgningen fandt 24. nov. 2026
RUN_TEST = True  # True: vis testtal og grafer. Testen er kørt 24. nov. 2026 og må ikke bruges til at vælge noget


diabetes = pd.read_csv("diabetes_dataset.csv") #læs

X = diabetes.drop(columns=["Diabetes_012"])
y = diabetes["Diabetes_012"]

# 15 % til test. stratify=y giver samme andel af hver klasse i træning og test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# Fjern prædiabetes (1) fra træning og test
X_train, y_train = X_train[y_train != 1], y_train[y_train != 1]
X_test, y_test = X_test[y_test != 1], y_test[y_test != 1]

# Diabetes (2) hedder nu 1, fordi sklearn regner for klassen, der hedder 1
y_train, y_test = y_train.replace(2, 1), y_test.replace(2, 1)


# Robust skalering af de 7 kolonner, der ikke er 0/1 (afsnit 4.3.4)
scaler = RobustScaler()

cols_to_scale = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']

# Kopier, så X_train og X_test ikke ændres. Log af BMI gør den lange hale mod høje værdier kortere.
# log1p betyder log(1 + BMI)
X_train_scaled, X_test_scaled = X_train.copy(), X_test.copy()
X_train_scaled["BMI"] = np.log1p(X_train_scaled["BMI"])
X_test_scaled["BMI"] = np.log1p(X_test_scaled["BMI"])

# Scaleren lærer median og IQR af træningsdata alene og bruger dem på begge, så testdata ikke påvirker træningen
X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train_scaled[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test_scaled[cols_to_scale])

# 3 folds med samme andel diabetes i hver (afsnit 4.5.1)
validation = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
f2_diabetes = make_scorer(fbeta_score, beta=2)  # F2 for diabetes: en overset diabetiker tæller 2 gange så meget som en falsk alarm

# De tre modeller, før søgningen har valgt deres hyperparametre
untrained_models = {
    "knn": KNeighborsClassifier(),
    "logreg": LogisticRegression(max_iter=1000),
    "rf": RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=42),
}

# De værdier, søgningen må vælge imellem (de samme som i vores første RandomizedSearchCV).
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
    trained_models = {}
    thresholds = {}

    # For hver model: prøv 8 tilfældige kombinationer af hyperparametre.
    # Hver kombination får sin egen bedste tærskel, og kombinationerne sammenlignes på F2 for diabetes ved den tærskel.
    # Hyperparametre og tærskel findes altså i samme søgning.
    for model_name in untrained_models:
        model_with_threshold = TunedThresholdClassifierCV(untrained_models[model_name], cv=validation, scoring=f2_diabetes)
        search = RandomizedSearchCV(
            model_with_threshold,
            parameter_options[model_name],
            n_iter=8,
            scoring=f2_diabetes,
            cv=validation,  # hver af de 8 kombinationer prøves på de 3 folds
            n_jobs=-1,
            random_state=42,
        )

        start = time.perf_counter()
        search.fit(X_train_scaled, y_train)
        seconds = time.perf_counter() - start  # hele søgningens tid (tabel 5.1-5.3)

        best = search.best_estimator_  # den bedste kombination, trænet på alle træningsdata
        trained_models[model_name] = best.estimator_
        thresholds[model_name] = best.best_threshold_

        # Krydsvaliderede forudsigelser fra den bedste kombination (tabel 5.4)
        crossval = cross_val_predict(best, X_train_scaled, y_train, cv=validation, n_jobs=-1)



        #Print search results
        print(f"\n{model_name}: {search.best_params_}")
        print(f"CV F2 (diabetes) = {search.best_score_:.3f}, time {seconds:.0f} s")  # tabel 5.1-5.3
        print("Threshold:", best.best_threshold_)  # alle decimaler, så den kan skrives ind i else-grenen nedenfor
        print(
            f"Diabetes: precision {precision_score(y_train, crossval):.3f}",  # tabel 5.4
            f"recall {recall_score(y_train, crossval):.3f}",
            f"F1 {f1_score(y_train, crossval):.3f}",
            f"F2 {fbeta_score(y_train, crossval, beta=2):.3f}",
        )
        
else:
    # Værdierne, søgningen ovenfor fandt 24. nov. 2026, for den endelige model (logistisk regression)
    logreg = LogisticRegression(C=100, class_weight="balanced", max_iter=1000)
    logreg.fit(X_train_scaled, y_train)
    trained_models = {"logreg": logreg}
    thresholds = {"logreg": 0.4134993956476529}
    

if RUN_TEST:
    # Logistisk regression på testdata ved den tunede tærskel
    test_probabilities = trained_models["logreg"].predict_proba(X_test_scaled)[:, 1]
    test_predictions = (test_probabilities >= thresholds["logreg"]).astype(int)

    # Precision, recall, F1 og F2 for hver klasse (tabel 5.5). sklearn regner for klassen, der hedder 1,
    # så det første par er diabetes. For de raske bytter vi 0 og 1 med 1 - y, så de raske hedder 1.
    
    
    #Print Test results
    for class_name, y_true, y_pred in [("Diabetes", y_test, test_predictions), ("No diabetes", 1 - y_test, 1 - test_predictions)]:
        print(
            f"Logistic Regression test, {class_name}:",
            f"precision {precision_score(y_true, y_pred):.3f}",
            f"recall {recall_score(y_true, y_pred):.3f}",
            f"F1 {f1_score(y_true, y_pred):.3f}",
            f"F2 {fbeta_score(y_true, y_pred, beta=2):.3f}",
        )

    # Confusion matrix ved den tunede tærskel (figur 5.1) og ROC-kurve (figur 5.2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, test_predictions, display_labels=["No diabetes", "Diabetes"], cmap="Blues", ax=axes[0])
    RocCurveDisplay.from_predictions(y_test, test_probabilities, name="Logistic Regression", plot_chance_level=True, ax=axes[1])
    fig.suptitle("Logistic Regression, test data")
    plt.show()
