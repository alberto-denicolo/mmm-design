"""Information and optimal design for marketing mix models."""

from mmm_design.api import (
    MODERATE_PRIOR,
    VAGUE_PRIOR,
    ChannelPrior,
    fisher_information,
    identifiability_index,
    optimal_flighting,
    price_of_information,
)
from mmm_design.transforms import geometric_adstock, hill, transfer_function

__version__ = "0.1.0"

__all__ = [
    "ChannelPrior",
    "MODERATE_PRIOR",
    "VAGUE_PRIOR",
    "fisher_information",
    "geometric_adstock",
    "hill",
    "identifiability_index",
    "optimal_flighting",
    "price_of_information",
    "transfer_function",
    "__version__",
]
