"""Small helpers shared by the Hydra entry points."""
from hydra.core.hydra_config import HydraConfig


def model_name() -> str:
    """Name of the selected model config (e.g. 'logreg'), from the Hydra choice `model=...`."""
    return HydraConfig.get().runtime.choices["model"]
