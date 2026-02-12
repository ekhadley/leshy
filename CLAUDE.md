# Leshy

Interactive token explorer for TransformerLens HookedTransformer models. A small package installable via `uv` from GitHub.

## What It Is

A single-function entry point (`leshy.explore(model)` or similar) that:
- Takes a `HookedTransformer` instance
- Launches a Flask server + opens a browser tab
- Shows an interactive 2D canvas where you can step through tokens, sample new ones, and explore branching completions

Designed to be called from Jupyter notebooks or scripts. Always opens a browser, never renders as a Jupyter widget.

## Architecture

- **Backend:** Flask, single session (one model, one tree state)
- **Frontend:** HTML5 Canvas-based infinite 2D pan/zoom grid
- **No activation caching** - just forward passes for logits. Keep VRAM usage minimal.
- **Single function entry point** - the user passes a HookedTransformer and optionally an initial prompt string

## Project Structure

```
leshy/
├── pyproject.toml          # package config, dependencies
├── src/
│   └── leshy/
│       ├── __init__.py     # exports the main `explore()` function
│       ├── server.py       # Flask app, API routes
│       ├── session.py      # Token tree state, model interaction
│       └── static/
│           ├── index.html
│           └── app.js      # Canvas renderer + interaction
```

Uses `src/` layout since this is an installable package (not a flat research project).

## Features (Current Scope)

### Token display
- Tokens rendered as tiles on a 2D canvas
- Hover a token tile to see: top-k next-token predictions with logits and probabilities
- Click a token from the top-k list to force-append it

### Actions
- **Append top token**: greedy decode, appends the argmax token
- **Sample from distribution**: samples one token from the full softmax distribution

### Tree branching
- At any token position, the user can branch: creating a fork in the sequence
- Branches are laid out spatially on the 2D canvas (tree spreads visually)
- Can pan/zoom to navigate the tree

### Navigation
- Canvas supports click-drag to pan, scroll to zoom
- Tokens are interactive (hover for info, click for actions)

## API Design

```python
from leshy import explore

# Minimal usage
explore(model)

# With initial prompt
explore(model, prompt="The capital of France is")
```

The function blocks (runs the Flask server) until the user closes it or hits Ctrl+C. It should print the URL to stdout.

## Technical Notes

- Model runs on whatever device it's already on. Don't move it.
- Forward pass only (no `run_with_cache`). Just get logits at the last position.
- The token tree is stored server-side as a tree data structure. Each node holds: token_id, token string, logits/probs for the top-k next tokens.
- Flask serves both the API (JSON) and the static frontend files.
- Use `webbrowser.open()` to launch the browser.
- The server blocks (runs in the foreground). User hits Ctrl+C to stop. Simple and predictable.

## Dependencies

- `flask`
- `transformer_lens` (peer dependency - user provides the model, don't pin a version)
- `torch` (peer dependency)

## TODOs

### Bugs
- `sample_until_branch` uses greedy decode (`append_top`) despite the name — should actually sample

### Features
- **Delete / prune branches**: ability to remove a node and its subtree from the tree
- **Temperature control**: UI for setting sampling temperature
- **Token search**: in the bottom-right preview panel, add a search box to search through the full vocabulary, not just show top-N predictions. Let the user find and append arbitrary tokens.
- **Return activations on exit**: change the API so `acts = explore(model, ...)` is possible. Add a frontend button to select a token and "return" — the server exits and the function returns logits or an ActivationCache for that token. Requires switching from a bare forward pass to `run_with_cache` (at least for the selected token on exit).
- **SAE feature support**: if the user passes a `HookedSAETransformer` instead of a `HookedTransformer`, show SAE feature info alongside token predictions (e.g. top active features, feature activations). Detect model type and enable this automatically.

### Cleanup
- ~~Rename all "top5" variables/references to reflect the actual top-k (currently 20). Update CLAUDE.md spec language too.~~ Done.

## Style

Follow `interp_guide.md` conventions where applicable:
- `import torch as t`
- Type hints on function signatures
- Minimal docstrings
- Fail loudly
- Low line count
