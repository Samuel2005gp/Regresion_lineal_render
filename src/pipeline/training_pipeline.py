from sklearn.model_selection import train_test_split

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.models.train_model import train_model, save_model
from src.models.evaluate_model import evaluate_model


def run_training_pipeline(path):
    df = load_data(path)

    X, y = preprocess_data(df)
    X = build_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(X_train, y_train)

    mse, r2 = evaluate_model(model, X_test, y_test)

    print("MSE:", mse)
    print("R2:", r2)

    # ✅ GUARDAR AQUÍ (dentro del scope)
    save_model(model)

    return model


# ✅ Punto de entrada correcto
if __name__ == "__main__":
    run_training_pipeline("data/horas_estudio.csv")