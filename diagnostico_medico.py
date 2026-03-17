import numpy as np
import json
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve, confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

# Esqueleto para empezar
def explorar_datos_salud():
    """Comienza tu análisis aquí"""

    # Cargar datos de salud (simulados para este ejercicio)
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=1000, n_features=8,
                              n_informative=5, n_classes=2,
                              random_state=42)

    feature_names = ['Edad', 'Presión Arterial', 'Colesterol', 'Glucosa', 
                     'IMC', 'Fumador', 'Actividad Física', 'Historial Familiar']

    print(" Análisis de Datos de Salud Cardíaca")
    print(f"Muestras: {X.shape[0]}, Características: {X.shape[1]}")
    print(f"Pacientes sanos: {sum(y==0)}, Pacientes con riesgo: {sum(y==1)}")

    return X, y, feature_names

#  Continúa desde aquí...

X, y, feature_names = explorar_datos_salud()

# Prepocesamiento de datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


# Definición y entrenamiento de los modelos
modelos = {
    'Regresión Logística':   LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting':     GradientBoostingClassifier(n_estimators=200, random_state=42),
    'SVM':                   SVC(probability=True, random_state=42),
    'K-Nearest Neighbors':   KNeighborsClassifier(n_neighbors=7),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = {}

for nombre, modelo in modelos.items():
    scores = cross_val_score(modelo, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
    cv_scores[nombre] = {'mean': float(scores.mean()), 'std': float(scores.std())}
    modelo.fit(X_train, y_train)
    print(f"{nombre}: AUC CV = {scores.mean():.4f} ± {scores.std():.4f}")


# Evaluación sobre el conjunto de prueba
metricas = {}
for nombre, modelo in modelos.items():
    y_pred  = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    metricas[nombre] = {
        'accuracy':  float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall':    float(recall_score(y_test, y_pred)),
        'f1':        float(f1_score(y_test, y_pred)),
        'auc':       float(roc_auc_score(y_test, y_proba)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'roc': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
    }


# Análisis de importancia de variables
importancias = {}
rf = modelos['Random Forest']
gb = modelos['Gradient Boosting']
lr = modelos['Regresión Logística']

imp_lr = np.abs(lr.coef_[0])
imp_lr = imp_lr / imp_lr.sum()

for feat, i_rf, i_gb, i_lr in zip(feature_names,
                                    rf.feature_importances_,
                                    gb.feature_importances_,
                                    imp_lr):
    importancias[feat] = {
        'rf': float(i_rf), 'gb': float(i_gb), 'lr': float(i_lr),
        'combined': float(np.mean([i_rf, i_gb, i_lr])) # Importancia combinada
    }

resultado = {
    'feature_names': feature_names,
    'metricas': metricas,
    'importancias': importancias,
    'cv_scores': cv_scores,
    'distribucion': {'sanos': int(sum(y==0)), 'riesgo': int(sum(y==1)), 'total': len(y)}
}

with open('./resultados_diagnostico.json', 'w') as f:
    json.dump(resultado, f, indent=2)

print("\nMejor modelo:", max(metricas.items(), key=lambda x: x[1]['auc'])[0])
print("JSON guardado.")