import re
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "news_clustering_model.joblib"
DATA_PATH = BASE_DIR / "news.csv"
RANDOM_STATE = 42
TEXT_CANDIDATES = ["text", "content", "article", "description", "body"]
TITLE_CANDIDATES = ["title", "headline"]

app = Flask(__name__)

def clean_text(value):
    value = "" if value is None else str(value)
    value = value.lower()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    lower_to_original = {str(column).lower(): column for column in df.columns}
    text_column = next(
        (lower_to_original[column] for column in TEXT_CANDIDATES if column in lower_to_original),
        None,
    )
    title_column = next(
        (lower_to_original[column] for column in TITLE_CANDIDATES if column in lower_to_original),
        None,
    )

    if text_column is None:
        object_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
        if not object_columns:
            raise ValueError("No text column found in the training dataset.")
        text_column = object_columns[0]

    raw_text = df[text_column].fillna("").astype(str)
    title_text = (
        df[title_column].fillna("").astype(str)
        if title_column is not None
        else pd.Series("", index=df.index)
    )
    clean_texts = (title_text + " " + raw_text).apply(clean_text)
    clean_texts = clean_texts[clean_texts.str.len() > 0].drop_duplicates().reset_index(drop=True)

    if len(clean_texts) < 2:
        raise ValueError("The training dataset must contain at least two non-empty articles.")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2 if len(clean_texts) >= 20 else 1,
        max_df=0.95,
        sublinear_tf=True,
    )
    features = vectorizer.fit_transform(clean_texts)
    cluster_count = min(4, max(2, len(clean_texts) - 1))
    kmeans = KMeans(
        n_clusters=cluster_count,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    kmeans.fit(features)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": kmeans}, MODEL_PATH)
    return vectorizer, kmeans


def load_model():
    if not MODEL_PATH.exists():
        return train_model()
    saved_model = joblib.load(MODEL_PATH)
    return saved_model["vectorizer"], saved_model["model"]


vectorizer, kmeans = load_model()
feature_names = vectorizer.get_feature_names_out()


def cluster_keywords(model, names, top_n=8):
    result = {}
    for cluster_id, center in enumerate(model.cluster_centers_):
        top_indices = center.argsort()[::-1][:top_n]
        result[cluster_id] = [names[index] for index in top_indices]
    return result


keywords_by_cluster = cluster_keywords(kmeans, feature_names)


def predict_news_cluster(title, content=""):
    text = clean_text(f"{title} {content}")
    vector = vectorizer.transform([text])
    cluster_id = int(kmeans.predict(vector)[0])
    distances = kmeans.transform(vector)[0]
    return {
        "cluster_id": cluster_id,
        "cluster_name": f"Cluster {cluster_id}",
        "distance_to_centroid": float(distances[cluster_id]),
        "keywords": keywords_by_cluster[cluster_id],
    }


@app.post("/train")
def train():
    global vectorizer, kmeans, feature_names, keywords_by_cluster
    try:
        vectorizer, kmeans = train_model()
        feature_names = vectorizer.get_feature_names_out()
        keywords_by_cluster = cluster_keywords(kmeans, feature_names)
        return render_template(
            "index.html",
            result=None,
            title="",
            content="",
            error=None,
            message=f"Model trained successfully using {DATA_PATH.name}.",
            cluster_count=kmeans.n_clusters,
        )
    except (FileNotFoundError, ValueError) as error:
        return render_template(
            "index.html",
            result=None,
            title="",
            content="",
            error=str(error),
            message=None,
            cluster_count=kmeans.n_clusters,
        ), 400


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    title = ""
    content = ""
    error = None
    message = None

    if request.method == "POST":
        title = request.form.get("title", "").strip()
        content = request.form.get("content", "").strip()

        if not clean_text(f"{title} {content}"):
            error = "Enter a title or article description to find its cluster."
        else:
            result = predict_news_cluster(title, content)

    return render_template(
        "index.html",
        result=result,
        title=title,
        content=content,
        error=error,
        message=message,
        cluster_count=kmeans.n_clusters,
    )


if __name__ == "__main__":
    app.run(debug=True)
