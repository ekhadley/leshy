from dataclasses import dataclass, field

import torch as t
from transformer_lens import HookedTransformer


@dataclass
class TokenNode:
    id: int
    token_id: int
    token_str: str
    topk_token_ids: list[int] = field(default_factory=list)
    topk_token_strs: list[str] = field(default_factory=list)
    topk_logits: list[float] = field(default_factory=list)
    topk_probs: list[float] = field(default_factory=list)
    children: list['TokenNode'] = field(default_factory=list)
    parent_id: int | None = None


class Session:
    def __init__(self, model: HookedTransformer, prompt: str | list[int] | t.Tensor = ""):
        self.model = model
        self.nodes: dict[int, TokenNode] = {}
        self._next_id = 0

        if isinstance(prompt, list):
            tokens = t.tensor(prompt)
            str_tokens = [model.to_string(tid.item()) for tid in tokens]
        elif isinstance(prompt, t.Tensor):
            tokens = prompt.squeeze()
            assert tokens.ndim == 1, f"Expected 1D token tensor, got shape {prompt.shape}"
            str_tokens = [model.to_string(tid.item()) for tid in tokens]
        else:
            tokens = model.to_tokens(prompt, prepend_bos=True)[0]
            str_tokens = model.to_str_tokens(prompt, prepend_bos=True)

        # Build initial chain of nodes from the prompt
        chain = []
        prev_node = None
        for tok_id, tok_str in zip(tokens, str_tokens):
            node = self._make_node(tok_id.item(), tok_str, parent_id=prev_node.id if prev_node else None)
            if prev_node:
                prev_node.children.append(node)
            chain.append(node)
            prev_node = node

        # Compute predictions for all tokens in a single forward pass
        self._compute_predictions_batch(chain)

    def _make_node(self, token_id: int, token_str: str, parent_id: int | None = None) -> TokenNode:
        node = TokenNode(id=self._next_id, token_id=token_id, token_str=token_str, parent_id=parent_id)
        self.nodes[node.id] = node
        self._next_id += 1
        return node

    def _get_sequence_to(self, node_id: int) -> list[int]:
        """Walk up from node to root, return token_ids in order."""
        path = []
        nid = node_id
        while nid is not None:
            path.append(self.nodes[nid].token_id)
            nid = self.nodes[nid].parent_id
        return list(reversed(path))

    def _compute_predictions_batch(self, chain: list[TokenNode]):
        """Run a single forward pass and store top-k predictions for every node in the chain."""
        seq = [node.token_id for node in chain]
        tokens = t.tensor([seq], device=self.model.cfg.device)
        with t.no_grad():
            logits = self.model(tokens)  # (1, seq_len, vocab)
        for i, node in enumerate(chain):
            pos_logits = logits[0, i]
            probs = t.softmax(pos_logits, dim=-1)
            topk = t.topk(pos_logits, 20)
            node.topk_token_ids = topk.indices.tolist()
            node.topk_logits = topk.values.tolist()
            node.topk_probs = probs[topk.indices].tolist()
            node.topk_token_strs = [self.model.to_string(tid) for tid in topk.indices.tolist()]

    def _compute_predictions(self, node_id: int):
        """Run forward pass for the sequence ending at node_id, store top-k predictions on the node."""
        node = self.nodes[node_id]
        seq = self._get_sequence_to(node_id)
        tokens = t.tensor([seq], device=self.model.cfg.device)
        with t.no_grad():
            logits = self.model(tokens)  # (1, seq_len, vocab)
        last_logits = logits[0, -1]  # (vocab,)
        probs = t.softmax(last_logits, dim=-1)

        topk = t.topk(last_logits, 20)
        node.topk_token_ids = topk.indices.tolist()
        node.topk_logits = topk.values.tolist()
        node.topk_probs = probs[topk.indices].tolist()
        node.topk_token_strs = [self.model.to_string(tid) for tid in topk.indices.tolist()]

    def append_top(self, node_id: int) -> int:
        """Append the argmax token as a child of node_id. Returns new node id."""
        parent = self.nodes[node_id]
        assert parent.topk_token_ids, "No predictions computed for this node"
        tok_id = parent.topk_token_ids[0]
        tok_str = parent.topk_token_strs[0]
        child = self._make_node(tok_id, tok_str, parent_id=node_id)
        parent.children.append(child)
        self._compute_predictions(child.id)
        return child.id

    def sample(self, node_id: int) -> int:
        """Sample a token from the distribution at node_id. Returns new node id."""
        parent = self.nodes[node_id]
        seq = self._get_sequence_to(node_id)
        tokens = t.tensor([seq], device=self.model.cfg.device)
        with t.no_grad():
            logits = self.model(tokens)
        last_logits = logits[0, -1]
        probs = t.softmax(last_logits, dim=-1)
        tok_id = t.multinomial(probs, 1).item()
        tok_str = self.model.to_string(tok_id)
        child = self._make_node(tok_id, tok_str, parent_id=node_id)
        parent.children.append(child)
        self._compute_predictions(child.id)
        return child.id

    def sample_until_branch(self, node_id: int, prob_cutoff: float, max_length: int) -> int:
        """Greedily append top token until the next-token prediction is uncertain (top prob < cutoff)."""
        current_id = node_id
        for _ in range(max_length):
            current_id = self.append_top(current_id)
            node = self.nodes[current_id]
            if not node.topk_probs or node.topk_probs[0] < prob_cutoff:
                break
        return current_id

    def append_token(self, node_id: int, token_id: int) -> int:
        """Append a specific token as a child of node_id. Returns new node id."""
        parent = self.nodes[node_id]
        tok_str = self.model.to_string(token_id)
        child = self._make_node(token_id, tok_str, parent_id=node_id)
        parent.children.append(child)
        self._compute_predictions(child.id)
        return child.id

    def get_tree(self) -> dict:
        """Return the full tree as a JSON-serializable dict."""
        root = self.nodes[0]
        return self._node_to_dict(root)

    def _node_to_dict(self, node: TokenNode) -> dict:
        return {
            "id": node.id,
            "token_id": node.token_id,
            "token_str": node.token_str,
            "topk": [
                {"token_id": tid, "token_str": ts, "logit": l, "prob": p}
                for tid, ts, l, p in zip(node.topk_token_ids, node.topk_token_strs, node.topk_logits, node.topk_probs)
            ],
            "children": [self._node_to_dict(c) for c in node.children],
        }
