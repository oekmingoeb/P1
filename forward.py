# forward.py: feature selection for random forest med F2 for diabetes (afsnit 4.3.5).
# Samme data, split og folds som diabetes.py. Bruger aldrig testdata. Tager ca. 13 min.
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import (
    FixedThresholdClassifier,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import RobustScaler

# Samme data som i diabetes.py
diabetes = pd.read_csv("diabetes_dataset.csv")
X = diabetes.drop(columns=["Diabetes_012"])
y = diabetes["Diabetes_012"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# Fjern prædiabetes (1) fra træning. Testdata bruges ikke her
X_train, y_train = X_train[y_train != 1], y_train[y_train != 1]

# Diabetes (2) hedder nu 1, fordi sklearn regner for klassen, der hedder 1
y_train = y_train.replace(2, 1)

# Log af BMI og robust skalering, som i diabetes.py
scaler = RobustScaler()
cols_to_scale = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']
X_train_scaled = X_train.copy()
X_train_scaled["BMI"] = np.log1p(X_train_scaled["BMI"])
X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train_scaled[cols_to_scale])

# Samme folds og samme mål som i diabetes.py
validation = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
f2_diabetes = make_scorer(fbeta_score, beta=2)

# Random forest og dens tærskel, som søgningen i diabetes.py fandt dem 24. nov. 2026
forest = RandomForestClassifier(n_estimators=150, min_samples_leaf=20, max_depth=15, class_weight="balanced", n_jobs=-1, random_state=42)
rf_threshold = 0.44686716777297847  # rf's "Threshold" fra søgningen i diabetes.py

start = time.perf_counter()  # til tiden nederst

# Vælg de 5 features, der sammen giver højest F2 for diabetes, én feature ad gangen
selector = SequentialFeatureSelector(
    FixedThresholdClassifier(forest, threshold=rf_threshold),
    n_features_to_select=5,
    direction="forward",
    scoring=f2_diabetes,
    cv=validation,
)
selector.fit(X_train_scaled, y_train)
five_features = X_train_scaled.columns[selector.get_support()]

print("Valgte features:", list(five_features))

# Sammenlign 5 og 21 features. Hver får sin egen bedste tærskel, så sammenligningen er fair.
for name, columns in [("5 features", five_features), ("21 features", X_train_scaled.columns)]:
    forest_with_own_threshold = TunedThresholdClassifierCV(forest, cv=validation, scoring=f2_diabetes)
    scores = cross_val_score(forest_with_own_threshold, X_train_scaled[columns], y_train, cv=validation, scoring=f2_diabetes)
    print(f"{name}: CV F2 (diabetes) = {scores.mean():.3f}")

print(f"Færdig på {(time.perf_counter() - start) / 60:.1f} min")
