from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from mlrun.mlflow_tracking import log_event

DATA_PATHS = (APP_DIR / "users.csv", PROJECT_DIR / "data" / "users.csv")
DATA_PATH = next((path for path in DATA_PATHS if path.is_file()), None)
MODEL_PATH = APP_DIR / "name_gender_classifier.pkl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENDER_LABELS = ("male", "female", "none")


def prepare_training_data(source: pd.DataFrame) -> pd.DataFrame:
    missing_columns = {"name", "gender"} - set(source.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV is missing required column(s): {missing}.")

    data = source[["name", "gender"]].dropna().copy()
    data["name"] = data["name"].astype(str).str.strip().str.lower()
    data["gender"] = data["gender"].astype(str).str.strip().str.lower()
    data = data[
        (data["name"] != "") & data["gender"].isin(GENDER_LABELS)
    ].copy()

    label_counts = data.groupby("name")["gender"].nunique()
    valid_names = label_counts[label_counts == 1].index
    data = data[data["name"].isin(valid_names)].drop_duplicates(subset="name")

    if data.empty:
        raise ValueError("No valid training records were found in the CSV.")

    missing_labels = set(GENDER_LABELS) - set(data["gender"])
    if missing_labels:
        missing = ", ".join(sorted(missing_labels))
        raise ValueError(
            f"Training data must include all three labels: male, female, none. "
            f"Missing: {missing}."
        )

    return data


st.set_page_config(page_title="Train gender classifier", layout="centered")
st.title("Train the name gender classifier")
st.write(
    "Train a model from the labeled CSV, review the results, and save the "
    "model bundle used by `genderapp.py`."
)

if DATA_PATH is None:
    st.error(
        "users.csv was not found. Put it beside this script or in the "
        "project's data folder."
    )
    st.stop()

raw_data = pd.read_csv(DATA_PATH)
try:
    training_data = prepare_training_data(raw_data)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Training data")
st.caption(f"Loaded `{DATA_PATH.name}`. Invalid and conflicting names are excluded.")

data_col, records_col, classes_col = st.columns(3)
data_col.metric("CSV records", f"{len(raw_data):,}")
records_col.metric("Usable records", f"{len(training_data):,}")
classes_col.metric("Gender classes", str(training_data["gender"].nunique()))

class_counts = (
    training_data["gender"]
    .value_counts()
    .reindex(GENDER_LABELS, fill_value=0)
    .to_dict()
)
st.write("Records per class:", {label: int(count) for label, count in class_counts.items()})

if MODEL_PATH.is_file():
    st.info("An existing model is available. Training will replace it with the new model.")
else:
    st.info("Training will create the model file used by `genderapp.py`.")

if st.button("Train and save model", type="primary", key="train_model"):
    with st.spinner(
        "Loading the embedding model and training the classifier. "
        "This may take a few minutes..."
    ):
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(training_data["gender"])

        sentence_model = SentenceTransformer(MODEL_NAME)
        embeddings = sentence_model.encode(
            training_data["name"].tolist(),
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        components = min(50, embeddings.shape[0] - 1, embeddings.shape[1])
        pca = PCA(n_components=components, random_state=42)
        features = pca.fit_transform(embeddings)

        classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        classifier.fit(features, y)
        training_accuracy = float(classifier.score(features, y))

        model_bundle = {
            "classifier": classifier,
            "label_encoder": label_encoder,
            "pca": pca,
            "embedding_model": MODEL_NAME,
        }
        joblib.dump(model_bundle, MODEL_PATH)

        log_event(
            "Gender_Classification",
            "gender_training",
            params={
                "embedding_model": MODEL_NAME,
                "training_records": int(len(training_data)),
                "classes": ", ".join(label_encoder.classes_),
                "pca_components": int(components),
                "classifier": "LogisticRegression",
                "max_iter": 1000,
                "class_weight": "balanced",
            },
            metrics={"train_accuracy": training_accuracy},
            tags={"component": "gender-classification", "event_type": "training"},
            artifacts=(MODEL_PATH,),
        )

    st.session_state["training_result"] = {
        "records": len(training_data),
        "classes": len(label_encoder.classes_),
        "accuracy": training_accuracy,
    }

result = st.session_state.get("training_result")
if result:
    st.subheader("Training results")
    result_col, class_col, accuracy_col = st.columns(3)
    result_col.metric("Training records", f"{result['records']:,}")
    class_col.metric("Classes", str(result["classes"]))
    accuracy_col.metric("Training-set accuracy", f"{result['accuracy']:.1%}")
    st.caption(
        "Training-set accuracy is measured on the same records used to fit "
        "the model; it is not an independent test score."
    )
    st.success(f"Model saved to `{MODEL_PATH}` and training logged to MLflow.")
