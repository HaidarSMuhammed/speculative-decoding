"""Preallocated KV cache whose rollback is a pointer move instead of a tensor copy."""
import torch
from transformers.cache_utils import Cache, CacheLayerMixin


class RollbackLayer(CacheLayerMixin):
    is_sliding = False
    is_croppable = True

    def __init__(self, capacity=256):
        super().__init__()
        self.capacity, self.length = capacity, 0

    def lazy_initialization(self, key_states, value_states):
        b, h, _, d = key_states.shape
        self.keys = key_states.new_empty(b, h, self.capacity, d)
        self.values = value_states.new_empty(b, h, self.capacity, d)
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        end = self.length + key_states.shape[-2]
        if end > self.capacity:
            self._grow(end)
        self.keys[:, :, self.length:end] = key_states
        self.values[:, :, self.length:end] = value_states
        self.length = end
        return self.keys[:, :, :end], self.values[:, :, :end]

    def _grow(self, needed):
        while self.capacity < needed:
            self.capacity *= 2
        for name in ("keys", "values"):
            old = getattr(self, name)
            new = old.new_empty(*old.shape[:2], self.capacity, old.shape[-1])
            new[:, :, :self.length] = old[:, :, :self.length]
            setattr(self, name, new)

    def truncate(self, length):
        # Entries past `length` stay in the buffer and are overwritten by the next update.
        self.length = min(self.length, length)

    def get_seq_length(self):
        return self.length

    def get_mask_sizes(self, query_length):
        return self.length + query_length, 0

    def get_max_length(self):
        return -1


class RollbackCache(Cache):
    def __init__(self, n_layers, capacity=256):
        super().__init__(layers=[RollbackLayer(capacity) for _ in range(n_layers)])

    def truncate(self, length):
        for layer in self.layers:
            layer.truncate(length)
