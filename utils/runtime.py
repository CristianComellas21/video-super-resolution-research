import logging

from torch import nn
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def compile_model(
    model: nn.Module,
    config: DictConfig,
) -> nn.Module:
    if not config.enabled:
        return model

    logger.info(
        "Enabling model compilation: "
        "backend=%s mode=%s fullgraph=%s dynamic=%s",
        config.backend,
        config.mode,
        config.fullgraph,
        config.dynamic,
    )

    model.compile(
        backend=config.backend,
        mode=config.mode,
        fullgraph=config.fullgraph,
        dynamic=config.dynamic,
    )

    return model