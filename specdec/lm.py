"""The engine needs three things from a language model: `length`, `extend` and `truncate`."""
import torch

from .cache import RollbackCache


class CausalLM:
    """A Hugging Face causal LM together with the cache of the single sequence being decoded."""

    def __init__(self, model):
        self.model = model.eval()
        self.reset()

    def reset(self):
        self.cache = RollbackCache(self.model.config.num_hidden_layers)

    @property
    def length(self):
        return self.cache.get_seq_length()

    def truncate(self, length):
        self.cache.truncate(length)

    @torch.inference_mode()
    def extend(self, tokens, n_logits=1):
        """Append `tokens` to the cache and return the logits at the last `n_logits` positions."""
        ids = torch.tensor([tokens])
        # The attention mask is left to the model: it is causal and offset by the cache length.
        out = self.model(input_ids=ids, cache=self.cache, use_cache=True,
                         logits_to_keep=n_logits)
        return out.logits[0, -n_logits:]


class TableLM:
    """Second-order Markov chain with a known next-token distribution, for exactness tests."""

    def __init__(self, logits):
        self.table = logits  # [V, V, V]: previous token, last token -> next-token logits
        self.reset()

    def reset(self):
        self.tokens = []

    @property
    def length(self):
        return len(self.tokens)

    def truncate(self, length):
        del self.tokens[length:]

    def extend(self, tokens, n_logits=1):
        self.tokens.extend(tokens)
        t = self.tokens
        return torch.stack([self.table[t[i - 1], t[i]] for i in range(len(t) - n_logits, len(t))])
