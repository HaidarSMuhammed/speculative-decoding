import torch

# The test models are tiny: intra-op threading only adds synchronisation overhead.
torch.set_num_threads(1)
