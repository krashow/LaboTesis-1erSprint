# optuna_importancia.py
# Autor: Kevin Agrada
# Descripción: Optimización y visualización de importancia de hiperparámetros.

import optuna
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def objective(trial):

    n_estimators = trial.suggest_int("n_estimators", 10, 200)
    max_depth    = trial.suggest_int("max_depth", 2, 32)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return accuracy_score(y_test, preds)

if __name__ == "__main__":

    data, target = load_iris(return_X_y=True)
    global X_train, X_test, y_train, y_test
    X_train, X_test, y_train, y_test = train_test_split(
        data, target, test_size=0.2, random_state=42
    )

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=15)

    print("\n--- Mejores Hiperparámetros ---")
    print(study.best_params)
    print("\nGenerando gráfica de importancia...")
    fig = optuna.visualization.plot_param_importances(study)
    fig.show()
