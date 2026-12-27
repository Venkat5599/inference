import torch

from specdec.power import disable_power_throttling

disable_power_throttling()
# The test models are tiny. More threads only add waiting, above all with several workers.
torch.set_num_threads(1)
