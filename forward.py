# forward.py: feature selection for logistisk regression med F2 for diabetes (afsnit 4.3.5).
# Samme data, split og folds som diabetes.py. Bruger aldrig testdata. Tager ca. et halvt minut.
import time

import numpy as np
import pandas as pd
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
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

# Logistisk regression og dens tærskel, som søgningen i diabetes.py fandt dem 24. nov. 2026
Logistic_regression = LogisticRegression(C=100, class_weight="balanced", max_iter=1000)
logreg_threshold = 0.4134993956476529  # logreg's "Threshold" fra søgningen i diabetes.py

start = time.perf_counter()  # til tiden nederst

# Forward selection, én feature ad gangen:
#   runde 1: prøv hver af de 21 features alene, og behold den, der giver højest F2 på de 3 folds
#   runde 2: prøv hver af de 20 andre sammen med den første, og behold den bedste
#   og sådan videre, til der er 5. Modellen bruger hele vejen sin faste tærskel fra diabetes.py
selector = SequentialFeatureSelector(
    FixedThresholdClassifier(Logistic_regression, threshold=logreg_threshold),
    n_features_to_select=5,
    direction="forward",
    scoring=f2_diabetes,
    cv=validation,
)
selector.fit(X_train_scaled, y_train)  # her sker udvælgelsen; det er den, der tager det meste af tiden

# get_support() giver True for de 5 valgte og False for de andre 16. Vi tager navnene på dem med True.
# Navnene kommer i datasættets rækkefølge, ikke i den rækkefølge, de blev valgt
five_features = X_train_scaled.columns[selector.get_support()]

print("Valgte features:", list(five_features))

# Test: er 5 features lige så gode som alle 21? Løkken kører to gange: først de 5, så alle 21
for name, columns in [("5 features", five_features), ("21 features", X_train_scaled.columns)]:
    # Modellen finder sin egen tærskel igen, fordi færre features giver andre sandsynligheder (afsnit 4.5.4)
    logistic_regression_with_own_threshold = TunedThresholdClassifierCV(Logistic_regression, cv=validation, scoring=f2_diabetes)

    # Træn og mål F2 på de 3 folds med kun disse kolonner. Det giver 3 F2-tal, ét pr. fold
    fold_f2 = cross_val_score(
        logistic_regression_with_own_threshold,
        X_train_scaled[columns],
        y_train,
        cv=validation,
        scoring=f2_diabetes,
    )

    # Tallet i rapporten er gennemsnittet af de 3 (0.604 for 5 features, 0.611 for 21). De 3 fold-tal skrives efter
    print(f"{name}: CV F2 (diabetes) = {fold_f2.mean():.3f}, folds:", ", ".join(f"{f2:.4f}" for f2 in fold_f2))

# Samlet tid i minutter
print(f"Færdig på {(time.perf_counter() - start) / 60:.1f} min")
