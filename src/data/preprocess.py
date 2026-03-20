def preprocess_data(df):
    # Limpieza básica (puedes ampliarlo luego)
    df = df.dropna()

    X = df[['Horas_Estudio']]
    y = df['Calificacion']

    return X, y