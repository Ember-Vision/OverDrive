import dataclasses
import logging
from collections import abc
from typing import Any

from .locate import _convert_target_to_string
from .locate import locate

__all__ = ["instantiate"]


def dump_dataclass(obj: Any):
    """
    Dump a dataclass recursively into a dict that can be later instantiated.

    Args:
        obj: a dataclass object

    Returns:
        dict
    """
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError("dump_dataclass() requires an instance of a dataclass.")

    ret = {"_target_": _convert_target_to_string(type(obj))}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if dataclasses.is_dataclass(v):
            v = dump_dataclass(v)
        if isinstance(v, (list, tuple)):
            v = [dump_dataclass(x) if dataclasses.is_dataclass(x) else x for x in v]
        ret[f.name] = v
    return ret


def instantiate(cfg):
    """
    Recursively instantiate objects described by configuration values.

    A mapping with ``_target_`` defines a call. Its target can be a callable,
    a dotted import path, or a nested configuration that produces a callable.
    All remaining values are recursively instantiated and passed to the
    target as keyword arguments.

    Args:
        cfg: A mapping, list, tuple, OmegaConf container, or arbitrary value.
            Dataclass-backed ``DictConfig`` objects are converted to dataclass
            instances with ``OmegaConf.to_object``.

    Returns:
        The instantiated object, converted dataclass instance, or recursively
        processed container. Other mappings become dictionaries, ``ListConfig``
        objects become lists, and tuples remain tuples. Other values are
        returned unchanged.

    Raises:
        ImportError: If a string target cannot be located.
        TypeError: If the target is not callable or its call raises
            ``TypeError``.

    Examples:
        >>> cfg = {
        ...     "_target_": "builtins.dict",
        ...     "child": {"_target_": "builtins.dict", "value": 1},
        ... }
        >>> instantiate(cfg)
        {'child': {'value': 1}}
    """
    from omegaconf import DictConfig
    from omegaconf import ListConfig
    from omegaconf import OmegaConf

    if isinstance(cfg, (list, ListConfig)):
        return [instantiate(x) for x in cfg]

    if isinstance(cfg, tuple):
        return tuple(instantiate(x) for x in cfg)

    # If input is a DictConfig backed by dataclasses (i.e. omegaconf's structured config),
    # instantiate it to the actual dataclass.
    if isinstance(cfg, DictConfig) and dataclasses.is_dataclass(cfg._metadata.object_type):
        return OmegaConf.to_object(cfg)

    if isinstance(cfg, abc.Mapping) and "_target_" in cfg:
        # conceptually equivalent to hydra.utils.instantiate(cfg) with _convert_=all,
        # but faster: https://github.com/facebookresearch/hydra/issues/1200
        cfg = {k: instantiate(v) for k, v in cfg.items()}
        cls = cfg.pop("_target_")
        cls = instantiate(cls)

        if isinstance(cls, str):
            cls_name = cls
            cls = locate(cls_name)
            if cls is None:
                raise ImportError(cls_name)
        else:
            try:
                cls_name = cls.__module__ + "." + cls.__qualname__
            except Exception:
                # target could be anything, so the above could fail
                cls_name = str(cls)

        if not callable(cls):
            raise TypeError(f"_target_ {cls} does not define a callable object")

        try:
            return cls(**cfg)
        except TypeError as e:
            logger = logging.getLogger(__name__)
            arg_summary = ", ".join(f"{k}={type(v).__name__}" for k, v in cfg.items())
            logger.error(f"Error when instantiating {cls_name}!\n  Args: ({arg_summary})\n  Error: {e}")
            raise TypeError(f"Failed to instantiate {cls_name} with args ({arg_summary}): {e}") from e

    if isinstance(cfg, abc.Mapping):
        # Read values from the original config to preserve interpolation context.
        return {k: instantiate(v) for k, v in cfg.items()}

    return cfg  # return as-is if don't know what to do
