"""Locating and reading pretrained Taffy checkpoints.

A checkpoint is a ``config.json`` with the model's constructor arguments and a
``model.safetensors`` with its weights. It can live in a local directory or in
a Hugging Face Hub repository.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch

#: Default Hugging Face repository of the classification checkpoint.
CLASSIFIER_REPO = "WhyNotZJ/taffy-classifier"

#: Default Hugging Face repository of the regression checkpoint.
REGRESSOR_REPO = "WhyNotZJ/taffy-regressor"

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"

PathLike = Union[str, Path]


def resolve_checkpoint(
    model_path: Optional[PathLike], default_repo: str, allow_auto_download: bool = True
) -> Tuple[Path, Path]:
    """Find the configuration and weight files of a checkpoint.

    Parameters
    ----------
    model_path : str, Path or None
        One of:

        - a local directory containing ``config.json`` and ``model.safetensors``;
        - a local ``.safetensors`` file with ``config.json`` in the same directory;
        - a Hugging Face Hub repository id such as ``"namespace/name"``;
        - None, to use ``default_repo``.

    default_repo : str
        Repository id used when ``model_path`` is None.

    allow_auto_download : bool, default=True
        For a repository id: the local Hugging Face cache is always tried first,
        and the files are downloaded only if they are missing and this is True.

    Returns
    -------
    config_path, weights_path : Path
        Local paths of ``config.json`` and the ``.safetensors`` file.
    """
    if model_path is None:
        return _from_hub(default_repo, allow_auto_download)

    path = Path(model_path).expanduser()
    if path.is_dir():
        config_path, weights_path = path / CONFIG_NAME, path / WEIGHTS_NAME
        missing = [p.name for p in (config_path, weights_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Checkpoint directory '{path}' is missing: {', '.join(missing)}.")
        return config_path, weights_path

    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"Expected a '.safetensors' weight file, got '{path}'.")
        config_path = path.parent / CONFIG_NAME
        if not config_path.is_file():
            raise FileNotFoundError(f"No '{CONFIG_NAME}' next to the weight file '{path}'.")
        return config_path, path

    if isinstance(model_path, str) and _is_repo_id(model_path):
        return _from_hub(model_path, allow_auto_download)

    raise FileNotFoundError(f"No checkpoint found at '{model_path}'.")


def load_checkpoint(
    model_path: Optional[PathLike], default_repo: str, allow_auto_download: bool = True
) -> Tuple[Dict, Dict[str, torch.Tensor], Path]:
    """Read a checkpoint's configuration and weights.

    See :func:`resolve_checkpoint` for the accepted ``model_path`` values.

    Returns
    -------
    config : dict
        Keyword arguments for :class:`taffy.Taffy`.

    state_dict : dict of str to torch.Tensor
        Model weights, on CPU.

    weights_path : Path
        Local path of the weight file that was read.
    """
    from safetensors.torch import load_file

    config_path, weights_path = resolve_checkpoint(model_path, default_repo, allow_auto_download)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    state_dict = load_file(str(weights_path), device="cpu")
    return config, state_dict, weights_path


def _is_repo_id(text: str) -> bool:
    """True when ``text`` is a valid Hub repository id rather than a file name."""
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    if text.endswith((".safetensors", ".json")):
        return False
    try:
        validate_repo_id(text)
    except HFValidationError:
        return False
    return True


def _from_hub(repo_id: str, allow_auto_download: bool) -> Tuple[Path, Path]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    paths = []
    for filename in (CONFIG_NAME, WEIGHTS_NAME):
        try:
            local = hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
        except LocalEntryNotFoundError:
            if not allow_auto_download:
                raise FileNotFoundError(
                    f"'{filename}' from the Hugging Face repository '{repo_id}' is not in the local cache and "
                    f"automatic download is disabled. Set allow_auto_download=True to download it, or pass a "
                    f"local checkpoint directory as model_path."
                ) from None
            local = hf_hub_download(repo_id=repo_id, filename=filename)
        paths.append(Path(local))
    return paths[0], paths[1]
