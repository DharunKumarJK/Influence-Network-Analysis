import os
import io
import base64

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, flash, Response
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)
app.secret_key = "change-this-for-local-development"
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

REQUIRED_COLUMNS = ["creator", "video_title", "views", "likes", "comments", "shares", "subscribers"]
INTERACTION_COLUMNS = ["likes", "comments", "shares"]


def sample_path():
    return os.path.join(os.path.dirname(__file__), "sample_data.csv")


def load_data(path=None):
    try:
        df = pd.read_csv(path or sample_path())
    except UnicodeDecodeError:
        df = pd.read_csv(path or sample_path(), encoding="latin1")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required CSV columns: " + ", ".join(missing))

    for col in ["views", "likes", "comments", "shares", "subscribers"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    df["creator"] = df["creator"].fillna("Unknown Creator").astype(str).str.strip()
    df["video_title"] = df["video_title"].fillna("Untitled").astype(str).str.strip()
    if "comment_text" not in df.columns:
        df["comment_text"] = ""
    if "collaborated_with" not in df.columns:
        df["collaborated_with"] = ""

    df["comment_text"] = df["comment_text"].fillna("").astype(str)
    df["collaborated_with"] = df["collaborated_with"].fillna("").astype(str)
    df.attrs["engagement_data_available"] = bool(df[INTERACTION_COLUMNS].to_numpy().sum() > 0)
    df.attrs["comment_data_available"] = bool(df["comment_text"].str.strip().ne("").any())
    df["engagement_rate"] = np.where(
        df["views"] > 0,
        (df["likes"] + df["comments"] + df["shares"]) / df["views"] * 100,
        0
    )
    return df


def sentiment_label(text):
    text = str(text).lower()
    positive = ["good", "great", "amazing", "excellent", "love", "useful", "helpful", "best", "awesome", "super"]
    negative = ["bad", "poor", "hate", "worst", "boring", "fake", "waste", "terrible", "dislike", "disappoint"]
    pos = sum(word in text for word in positive)
    neg = sum(word in text for word in negative)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def build_network(df):
    graph = nx.Graph()
    for _, row in df.iterrows():
        creator = "Creator: " + row["creator"]
        video = "Video: " + row["video_title"]
        graph.add_node(creator, node_type="creator")
        graph.add_node(video, node_type="video")
        graph.add_edge(creator, video, weight=1)
        collaborator = str(row.get("collaborated_with", "")).strip()
        if collaborator and collaborator.lower() != "nan":
            other = "Creator: " + collaborator
            graph.add_node(other, node_type="creator")
            graph.add_edge(creator, other, weight=1)
    return graph


def make_network_plot(df, max_creators=20):
    top_creators = (
        df.groupby("creator", as_index=False)["views"].sum()
        .sort_values("views", ascending=False)
        .head(max_creators)["creator"].tolist()
    )
    subset = df[df["creator"].isin(top_creators)].copy()
    graph = build_network(subset)
    fig, ax = plt.subplots(figsize=(12, 7), facecolor="#101827")
    ax.set_facecolor("#101827")
    if graph.number_of_nodes():
        pos = nx.spring_layout(graph, seed=21, k=0.75, iterations=80)
        creators = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "creator"]
        videos = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "video"]
        nx.draw_networkx_edges(graph, pos, alpha=0.22, width=0.8, edge_color="#8292aa", ax=ax)
        nx.draw_networkx_nodes(graph, pos, nodelist=videos, node_color="#a78bfa", node_size=100, alpha=0.85, ax=ax)
        nx.draw_networkx_nodes(graph, pos, nodelist=creators, node_color="#38bdf8", node_size=420, alpha=0.98, ax=ax)
        labels = {n: n.replace("Creator: ", "")[:22] for n in creators}
        nx.draw_networkx_labels(graph, pos, labels=labels, font_size=7, font_color="#e5edf8", font_weight="bold", ax=ax)
    ax.set_title(f"Top {len(top_creators)} creators and associated titles", color="#e5edf8", pad=14)
    ax.text(0.01, 0.01, "Blue: creator  •  Purple: title association", transform=ax.transAxes, color="#9fb0c8", fontsize=8)
    ax.axis("off")
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="#101827")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("utf-8"), len(top_creators)


def analyse(df):
    graph = build_network(df)
    degree = nx.degree_centrality(graph) if graph.number_of_nodes() > 1 else {n: 0 for n in graph}
    if graph.number_of_nodes() > 500:
        between = nx.betweenness_centrality(graph, k=min(100, graph.number_of_nodes()), weight="weight", seed=21)
    else:
        between = nx.betweenness_centrality(graph, weight="weight") if graph.number_of_nodes() > 2 else {n: 0 for n in graph}
    pagerank = nx.pagerank(graph, weight="weight") if graph.number_of_nodes() else {}
    creator_rows = []
    for creator in df["creator"].unique():
        node = "Creator: " + creator
        creator_df = df[df["creator"] == creator]
        creator_rows.append({
            "creator": creator, "records": int(len(creator_df)),
            "views": int(creator_df["views"].sum()),
            "subscribers": int(creator_df["subscribers"].max()),
            "engagement_rate": round(float(creator_df["engagement_rate"].mean()), 2) if df.attrs.get("engagement_data_available") else None,
            "degree": round(float(degree.get(node, 0)), 4),
            "betweenness": round(float(between.get(node, 0)), 4),
            "pagerank": round(float(pagerank.get(node, 0)), 6),
        })
    ranking = pd.DataFrame(creator_rows).sort_values(["pagerank", "views"], ascending=False).to_dict("records")
    comment_data_available = df.attrs.get("comment_data_available", False)
    if comment_data_available:
        sentiments = df.loc[df["comment_text"].str.strip().ne(""), "comment_text"].apply(sentiment_label)
        sentiment_counts, sentiment_total = sentiments.value_counts().to_dict(), int(len(sentiments))
    else:
        sentiment_counts, sentiment_total = {}, 0
    model_info = None
    engagement_data_available = df.attrs.get("engagement_data_available", False)
    features = ["views", "likes", "comments", "shares", "subscribers"]
    if engagement_data_available and len(df) >= 12 and df["engagement_rate"].nunique() > 1:
        threshold = df["engagement_rate"].median()
        y = (df["engagement_rate"] >= threshold).astype(int)
        if y.nunique() == 2 and y.value_counts().min() >= 2:
            X_train, X_test, y_train, y_test = train_test_split(df[features], y, test_size=0.25, random_state=42, stratify=y)
            model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            model_info = {"accuracy": round(accuracy_score(y_test, pred) * 100, 2), "samples": len(df), "target": "Above-median engagement", "features": features}
    plot, plotted_creators = make_network_plot(df)
    return {
        "graph": graph, "ranking": ranking, "sentiment_counts": sentiment_counts,
        "sentiment_total": sentiment_total, "comment_data_available": comment_data_available,
        "engagement_data_available": engagement_data_available, "plot": plot,
        "plotted_creators": plotted_creators, "model_info": model_info,
        "total_creators": int(df["creator"].nunique()), "total_titles": int(df["video_title"].nunique()),
        "total_records": int(len(df)), "total_views": int(df["views"].sum()),
        "total_interactions": int((df["likes"] + df["comments"] + df["shares"]).sum()),
        "avg_engagement": round(float(df["engagement_rate"].mean()), 2) if engagement_data_available else None,
        "df": df
    }


@app.route("/", methods=["GET", "POST"])
def index():
    try:
        if request.method == "POST":
            file = request.files.get("dataset")
            if not file or not file.filename:
                flash("Choose a CSV file first.", "error")
                return redirect(url_for("index"))
            if not file.filename.lower().endswith(".csv"):
                flash("Please upload a .csv file.", "error")
                return redirect(url_for("index"))
            path = os.path.join(UPLOAD_FOLDER, "current_dataset.csv")
            file.save(path)
            return redirect(url_for("dashboard", source="upload"))
        return render_template("index.html")
    except Exception as exc:
        flash(str(exc), "error")
        return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    try:
        source = request.args.get("source", "sample")
        path = os.path.join(UPLOAD_FOLDER, "current_dataset.csv") if source == "upload" else sample_path()
        if not os.path.exists(path):
            path = sample_path()
        df = load_data(path)
        result = analyse(df)
        return render_template("dashboard.html", result=result, source=source)
    except Exception as exc:
        flash("Analysis could not be completed: " + str(exc), "error")
        return redirect(url_for("index"))


@app.route("/download-report")
def download_report():
    source = request.args.get("source", "sample")
    path = os.path.join(UPLOAD_FOLDER, "current_dataset.csv") if source == "upload" else sample_path()
    if not os.path.exists(path):
        path = sample_path()
    df = load_data(path)
    result = analyse(df)
    report = pd.DataFrame(result["ranking"])
    return Response(report.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=influence_ranking_report.csv"})


if __name__ == "__main__":
    app.run(debug=True)
