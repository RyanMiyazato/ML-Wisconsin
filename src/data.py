
import pandas as pd

from sklearn.datasets import load_breast_cancer


def load_data():

    # Carregamento do dataset
    dataset = load_breast_cancer()

    # Variáveis independentes
    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    # Variável dependente
    y = pd.Series(
        dataset.target,
        name="diagnosis"
    )

    # Construção do DataFrame completo
    df = X.copy()
    df["diagnosis"] = y

    # Dicionário de classes
    diagnosis_names = {
        0: "Maligno",
        1: "Benigno"
    }

    df["diagnosis_name"] = (
        df["diagnosis"].map(diagnosis_names)
    )

    return df, X, y, dataset


def get_diagnosis_distribution(df):

    distribution = (
        df["diagnosis_name"]
        .value_counts()
        .reindex(["Maligno", "Benigno"], fill_value=0)
    )

    return distribution
