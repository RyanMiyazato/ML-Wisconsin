
# ============================================================
# CANCER ML PROJECT
# MACHINE LEARNING + STREAMLIT DASHBOARD
# ============================================================

import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    learning_curve
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data import load_data, get_diagnosis_distribution
from src.models import get_models


# ============================================================
# 1. CONFIGURAÇÃO DO STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Cancer ML Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧬 Breast Cancer ML Dashboard")

st.markdown(
    """
    Dashboard interativo de Machine Learning para análise,
    treinamento e classificação de tumores mamários.
    """
)

st.caption(
    "Python | Scikit-learn | Pandas | Plotly | Streamlit"
)

st.divider()


# ============================================================
# 2. DIRETÓRIOS
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ============================================================
# 3. CARREGAMENTO DOS DADOS
# ============================================================

@st.cache_data
def get_dataset():

    return load_data()


df, X, y, dataset = get_dataset()


# ============================================================
# 4. FILTRO GLOBAL DE DIAGNÓSTICO
# ============================================================

st.sidebar.title("🧬 Navigation")

st.sidebar.subheader("Diagnosis Filter")

diagnosis_options = {
    "Todos os diagnósticos": "All",
    "Benigno": 1,
    "Maligno": 0
}

selected_diagnosis = st.sidebar.selectbox(
    "Selecione o diagnóstico:",
    list(diagnosis_options.keys())
)

selected_value = diagnosis_options[selected_diagnosis]

if selected_value == "All":

    filtered_df = df.copy()

else:

    filtered_df = df[
        df["diagnosis"] == selected_value
    ].copy()


filtered_X = filtered_df.drop(
    columns=["diagnosis", "diagnosis_name"]
)

filtered_y = filtered_df["diagnosis"]


st.sidebar.info(
    f"Diagnóstico: {selected_diagnosis}\n\n"
    f"Registros encontrados: {len(filtered_df)}"
)


# ============================================================
# 5. NAVEGAÇÃO
# ============================================================

page = st.sidebar.radio(
    "Dashboard Pages",
    [
        "Overview",
        "Data Analysis",
        "Model Training",
        "Model Evaluation",
        "Prediction"
    ]
)


# ============================================================
# 6. FUNÇÃO DE TREINAMENTO
# ============================================================

def train_all_models(test_size):

    # Divisão dos dados
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    models = get_models()

    trained_models = {}
    results = {}
    predictions = {}

    for name, model in models.items():

        # TRAINING
        model.fit(X_train, y_train)

        # TESTING
        y_pred = model.predict(X_test)

        y_proba = model.predict_proba(X_test)[:, 1]

        trained_models[name] = model

        # MÉTRICAS
        results[name] = {

            "Accuracy": accuracy_score(
                y_test, y_pred
            ),

            "Precision": precision_score(
                y_test, y_pred, zero_division=0
            ),

            "Recall Maligno": recall_score(
                y_test, y_pred,
                pos_label=0,
                zero_division=0
            ),

            "Recall Benigno": recall_score(
                y_test, y_pred,
                pos_label=1,
                zero_division=0
            ),

            "F1-Score": f1_score(
                y_test, y_pred,
                zero_division=0
            ),

            "ROC-AUC": roc_auc_score(
                y_test, y_proba
            )
        }

        predictions[name] = {

            "y_pred": y_pred,

            "y_proba": y_proba,

            "confusion_matrix": confusion_matrix(
                y_test,
                y_pred,
                labels=[0, 1]
            )
        }

    return {

        "models": trained_models,

        "results": pd.DataFrame(results).T,

        "predictions": predictions,

        "X_train": X_train,

        "X_test": X_test,

        "y_train": y_train,

        "y_test": y_test
    }


# ============================================================
# 7. OVERVIEW
# ============================================================

if page == "Overview":

    st.header("📊 Dataset Overview")

    st.write(
        "Visão geral dos dados disponíveis, "
        "considerando o filtro de diagnóstico selecionado."
    )

    total_samples = len(filtered_df)

    malignant = int(
        (filtered_df["diagnosis"] == 0).sum()
    )

    benign = int(
        (filtered_df["diagnosis"] == 1).sum()
    )

    # Indicadores
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Samples",
        total_samples
    )

    col2.metric(
        "Features",
        X.shape[1]
    )

    col3.metric(
        "Malignant Cases",
        malignant
    )

    col4.metric(
        "Benign Cases",
        benign
    )

    st.divider()

    # Distribuição dos diagnósticos
    st.subheader("Diagnosis Distribution")

    distribution = pd.DataFrame({

        "Diagnosis": [
            "Maligno",
            "Benigno"
        ],

        "Quantity": [
            malignant,
            benign
        ]

    })

    fig = px.pie(
        distribution,
        names="Diagnosis",
        values="Quantity",
        hole=0.45,
        color="Diagnosis",
        color_discrete_map={
            "Maligno": "#EF4444",
            "Benigno": "#22C55E"
        },
        title="Distribution of Diagnoses"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Dataset
    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(20),
        use_container_width=True
    )

    # Estatísticas
    st.subheader("Statistical Information")

    st.dataframe(
        filtered_X.describe().T,
        use_container_width=True
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Dataset Dimensions")

        st.write(filtered_df.shape)

    with col2:

        st.write("Missing Values")

        st.write(
            int(filtered_df.isnull().sum().sum())
        )


# ============================================================
# 8. DATA ANALYSIS
# ============================================================

elif page == "Data Analysis":

    st.header("🔎 Exploratory Data Analysis")

    st.write(
        "Explore as características dos tumores "
        "utilizando o filtro de diagnóstico."
    )

    st.divider()

    # Seleção de características
    selected_feature = st.selectbox(
        "Select a Feature:",
        filtered_X.columns.tolist()
    )

    # Histograma
    st.subheader("Feature Distribution")

    fig = px.histogram(
        filtered_df,
        x=selected_feature,
        marginal="box",
        color="diagnosis_name",
        color_discrete_map={
            "Maligno": "#EF4444",
            "Benigno": "#22C55E"
        },
        title=f"Distribution of {selected_feature}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Boxplot
    st.subheader("Feature Boxplot")

    fig = px.box(
        filtered_df,
        y=selected_feature,
        color="diagnosis_name",
        color_discrete_map={
            "Maligno": "#EF4444",
            "Benigno": "#22C55E"
        },
        title=f"Boxplot - {selected_feature}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Correlação
    st.subheader("Correlation Matrix")

    correlation = filtered_X.corr()

    fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Comparação de características
    st.subheader("Feature Comparison")

    selected_features = st.multiselect(
        "Choose features:",
        filtered_X.columns.tolist(),
        default=filtered_X.columns[:4].tolist()
    )

    if selected_features:

        comparison_df = filtered_df[
            selected_features + ["diagnosis_name"]
        ].melt(
            id_vars="diagnosis_name",
            var_name="Feature",
            value_name="Value"
        )

        fig = px.box(
            comparison_df,
            x="Feature",
            y="Value",
            color="diagnosis_name",
            color_discrete_map={
                "Maligno": "#EF4444",
                "Benigno": "#22C55E"
            },
            title="Feature Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # PCA
    st.subheader("Principal Component Analysis - PCA")

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(filtered_X)

    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(scaled_data)

    pca_df = pd.DataFrame({

        "PCA 1": pca_data[:, 0],

        "PCA 2": pca_data[:, 1],

        "Diagnosis": filtered_df["diagnosis_name"].values

    })

    fig = px.scatter(
        pca_df,
        x="PCA 1",
        y="PCA 2",
        color="Diagnosis",
        color_discrete_map={
            "Maligno": "#EF4444",
            "Benigno": "#22C55E"
        },
        title="PCA - Tumor Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.metric(
        "Explained Variance",
        f"{pca.explained_variance_ratio_.sum():.2%}"
    )


# ============================================================
# 9. MODEL TRAINING
# ============================================================

elif page == "Model Training":

    st.header("🚀 Model Training Center")

    st.write(
        "Treine diferentes algoritmos e compare "
        "seus resultados."
    )

    st.info(
        "O treinamento sempre utiliza todas as classes "
        "(malignos e benignos), independentemente "
        "do filtro de visualização."
    )

    st.divider()

    test_size = st.slider(
        "Test Dataset Size (%)",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    st.write(
        f"Training: {100-test_size}% | Testing: {test_size}%"
    )

    if st.button(
        "🚀 Start Model Training",
        type="primary"
    ):

        with st.spinner("Training models..."):

            result = train_all_models(
                test_size / 100
            )

            # Salvar resultados na sessão
            st.session_state["training_result"] = result

            # Salvar modelos
            for name, model in result["models"].items():

                filename = (
                    name.lower().replace(" ", "_")
                    + ".joblib"
                )

                joblib.dump(
                    model,
                    os.path.join("models", filename)
                )

            # Salvar CSV
            result["results"].to_csv(
                "outputs/model_comparison.csv"
            )

        st.success(
            "All models trained successfully!"
        )

    # Mostrar resultados
    if "training_result" in st.session_state:

        result = st.session_state["training_result"]

        st.divider()

        st.subheader("Training Results")

        results_df = result["results"]

        st.dataframe(
            results_df.style.format("{:.4f}"),
            use_container_width=True
        )

        # Melhor modelo
        best_model = (
            results_df["F1-Score"].idxmax()
        )

        st.success(
            f"Best Model: {best_model}"
        )

        # Download CSV
        st.download_button(
            "Download Results CSV",
            data=results_df.to_csv().encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

        st.divider()

        # Cross Validation
        st.subheader("Cross Validation")

        if st.button("Run Cross Validation"):

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            models = get_models()

            cv_results = []

            progress = st.progress(0)

            for i, (name, model) in enumerate(
                models.items()
            ):

                scores = cross_val_score(
                    model,
                    result["X_train"],
                    result["y_train"],
                    cv=cv,
                    scoring="f1",
                    n_jobs=-1
                )

                cv_results.append({

                    "Model": name,

                    "Mean F1": scores.mean(),

                    "Standard Deviation": scores.std()

                })

                progress.progress(
                    (i + 1) / len(models)
                )

            cv_df = pd.DataFrame(cv_results)

            st.dataframe(
                cv_df.style.format({
                    "Mean F1": "{:.4f}",
                    "Standard Deviation": "{:.4f}"
                }),
                use_container_width=True
            )

            fig = px.bar(
                cv_df,
                x="Model",
                y="Mean F1",
                error_y="Standard Deviation",
                title="Cross Validation - F1 Score"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.session_state["cv_results"] = cv_df


# ============================================================
# 10. MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":

    st.header("📈 Model Evaluation")

    if "training_result" not in st.session_state:

        st.warning(
            "Please train the models first."
        )

    else:

        result = st.session_state["training_result"]

        results_df = result["results"]

        st.subheader("Model Selection")

        selected_model = st.selectbox(
            "Select a model:",
            list(result["models"].keys())
        )

        metrics = results_df.loc[selected_model]

        # Métricas principais
        st.subheader("Performance Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.2%}"
        )

        col2.metric(
            "Precision",
            f"{metrics['Precision']:.2%}"
        )

        col3.metric(
            "F1-Score",
            f"{metrics['F1-Score']:.2%}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Recall Maligno",
            f"{metrics['Recall Maligno']:.2%}"
        )

        col2.metric(
            "Recall Benigno",
            f"{metrics['Recall Benigno']:.2%}"
        )

        col3.metric(
            "ROC-AUC",
            f"{metrics['ROC-AUC']:.2%}"
        )

        st.divider()

        # Comparação de modelos
        st.subheader("Model Comparison")

        comparison = results_df.reset_index()

        comparison = comparison.rename(
            columns={"index": "Model"}
        )

        fig = px.bar(
            comparison,
            x="Model",
            y=[
                "Accuracy",
                "Precision",
                "Recall Maligno",
                "Recall Benigno",
                "F1-Score",
                "ROC-AUC"
            ],
            barmode="group",
            title="Comparison Between Models"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        # Matriz de confusão
        st.subheader("Confusion Matrix")

        cm = result["predictions"][
            selected_model
        ]["confusion_matrix"]

        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Maligno", "Benigno"],
            y=["Maligno", "Benigno"],
            labels={
                "x": "Predicted",
                "y": "Actual",
                "color": "Samples"
            },
            title="Confusion Matrix"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Linhas representam os diagnósticos reais. "
            "Colunas representam as previsões."
        )

        st.divider()

        # ROC
        st.subheader("ROC Curve")

        fig = go.Figure()

        for name, model in result["models"].items():

            probabilities = model.predict_proba(
                result["X_test"]
            )[:, 1]

            fpr, tpr, _ = roc_curve(
                result["y_test"],
                probabilities
            )

            auc = roc_auc_score(
                result["y_test"],
                probabilities
            )

            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC={auc:.3f})"
                )
            )

        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier",
                line=dict(dash="dash")
            )
        )

        fig.update_layout(
            title="ROC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        # Classification Report
        st.subheader("Classification Report")

        selected = result["models"][selected_model]

        report = classification_report(
            result["y_test"],
            selected.predict(result["X_test"]),
            labels=[0, 1],
            target_names=["Maligno", "Benigno"],
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).T

        st.dataframe(
            report_df.style.format("{:.4f}"),
            use_container_width=True
        )

        st.divider()

        # Feature Importance
        st.subheader("Feature Importance")


    importance_model = result["models"]["Random Forest"]

        # Verifica se é um Pipeline ou um modelo direto
    if hasattr(importance_model, "named_steps"):
        model = importance_model.named_steps["model"]
    else:
        model = importance_model

    # Verifica se o modelo possui importância das features
    if hasattr(model, "feature_importances_"):

        importances = model.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importances
        }).sort_values(
            by="Importance",
            ascending=False
        ).head(15)

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Feature Importance"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Este modelo não possui Feature Importance nativa.")


        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        # Learning Curve
        st.subheader("Learning Curve")

        best_model_name = results_df[
            "F1-Score"
        ].idxmax()

        best_model = result["models"][
            best_model_name
        ]

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        with st.spinner("Generating learning curve..."):

            train_sizes, train_scores, validation_scores = (
                learning_curve(
                    best_model,
                    result["X_train"],
                    result["y_train"],
                    cv=cv,
                    scoring="f1",
                    train_sizes=np.linspace(
                        0.1, 1.0, 8
                    ),
                    n_jobs=-1
                )
            )

        train_mean = train_scores.mean(axis=1)

        validation_mean = validation_scores.mean(axis=1)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=train_sizes,
                y=train_mean,
                mode="lines+markers",
                name="Training Score"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=train_sizes,
                y=validation_mean,
                mode="lines+markers",
                name="Validation Score"
            )
        )

        fig.update_layout(
            title=f"Learning Curve - {best_model_name}",
            xaxis_title="Training Samples",
            yaxis_title="F1-Score"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# 11. PREDICTION
# ============================================================

elif page == "Prediction":

    st.header("🔬 Cancer Classification Prediction")

    st.warning(
        "Esta funcionalidade é exclusivamente educacional "
        "e não substitui avaliação médica."
    )

    if "training_result" not in st.session_state:

        st.warning(
            "Please train the models before making predictions."
        )

    else:

        result = st.session_state["training_result"]

        st.write(
            "Informe os valores das características "
            "para gerar uma classificação."
        )

        selected_model = st.selectbox(
            "Choose a model:",
            list(result["models"].keys())
        )

        st.divider()

        st.subheader("Input Features")

        input_values = {}

        with st.form("prediction_form"):

            # Organizar campos em três colunas
            columns = st.columns(3)

            for i, feature in enumerate(X.columns):

                with columns[i % 3]:

                    input_values[feature] = st.number_input(
                        label=feature,
                        min_value=0.0,
                        value=float(X[feature].median()),
                        format="%.4f",
                        key=f"prediction_{feature}"
                    )

            submitted = st.form_submit_button(
                "Generate Prediction",
                type="primary"
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_values],
                columns=X.columns
            )

            model = result["models"][
                selected_model
            ]

            prediction = int(
                model.predict(input_df)[0]
            )

            probabilities = model.predict_proba(
                input_df
            )[0]

            diagnosis = (
                "Maligno"
                if prediction == 0
                else "Benigno"
            )

            confidence = probabilities[prediction]

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 0:

                    st.error(
                        f"Predicted Diagnosis: {diagnosis}"
                    )

                else:

                    st.success(
                        f"Predicted Diagnosis: {diagnosis}"
                    )

            with col2:

                st.metric(
                    "Predicted Class Probability",
                    f"{confidence:.2%}"
                )

            # Probabilidades de cada classe
            probability_df = pd.DataFrame({

                "Diagnosis": [
                    "Maligno",
                    "Benigno"
                ],

                "Probability": [
                    probabilities[0],
                    probabilities[1]
                ]

            })

            st.subheader("Class Probabilities")

            fig = px.bar(
                probability_df,
                x="Diagnosis",
                y="Probability",
                color="Diagnosis",
                color_discrete_map={
                    "Maligno": "#EF4444",
                    "Benigno": "#22C55E"
                },
                range_y=[0, 1],
                text_auto=".2%"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "As probabilidades são estimativas do modelo, "
                "não representam certeza diagnóstica."
            )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    **Cancer ML Project**

    Machine Learning | Python | Scikit-learn | Streamlit

    Educational Project - Breast Cancer Classification
    """
)
