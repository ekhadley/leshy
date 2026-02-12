import logging
import webbrowser
from pathlib import Path

import torch as t
from flask import Flask, jsonify, request, send_from_directory
from transformer_lens import HookedTransformer

from leshy.session import Session

STATIC_DIR = Path(__file__).parent / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR))
logging.getLogger("werkzeug").setLevel(logging.WARNING)
session: Session = None  # set by explore()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/tree")
def get_tree():
    return jsonify(session.get_tree())


@app.route("/api/append_top", methods=["POST"])
def append_top():
    node_id = request.json["node_id"]
    new_id = session.append_top(node_id)
    return jsonify({"new_node_id": new_id, "tree": session.get_tree()})


@app.route("/api/sample", methods=["POST"])
def sample():
    node_id = request.json["node_id"]
    new_id = session.sample(node_id)
    return jsonify({"new_node_id": new_id, "tree": session.get_tree()})


@app.route("/api/sample_until_branch", methods=["POST"])
def sample_until_branch():
    node_id = request.json["node_id"]
    prob_cutoff = request.json["prob_cutoff"]
    max_length = request.json["max_length"]
    new_id = session.sample_until_branch(node_id, prob_cutoff, max_length)
    return jsonify({"new_node_id": new_id, "tree": session.get_tree()})


@app.route("/api/append_token", methods=["POST"])
def append_token():
    node_id = request.json["node_id"]
    token_id = request.json["token_id"]
    new_id = session.append_token(node_id, token_id)
    return jsonify({"new_node_id": new_id, "tree": session.get_tree()})


def explore(model: HookedTransformer, prompt: str | list[int] | t.Tensor = "", port: int = 5391):
    """Open an interactive token explorer for the given model."""
    global session
    session = Session(model, prompt)
    url = f"http://localhost:{port}"
    print(f"Leshy running at {url}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    app.run(host="localhost", port=port, debug=False, use_reloader=False)
