# Leshy

Interactive token explorer for TransformerLens models. Step through tokens, sample new ones, and explore branching completions on a 2D canvas.

![screenshot](assets/screenshot.png)

## Install

```
uv add git+https://github.com/ek/leshy
```

## Usage

```python
from leshy import explore

explore(model)
explore(model, prompt="The capital of France is")
```

This opens a browser tab with the explorer UI. The server runs in the foreground until you Ctrl+C.

Expects a TransformerLens `HookedTransformer` instance. `torch` and `transformer_lens` are not pinned as dependencies — bring your own.
