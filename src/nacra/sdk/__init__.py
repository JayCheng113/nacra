"""The adapter SDK and the protocol's JSON Schemas, for adapters that do not import Nacra.

* :data:`SDK_PATH`: ``nacra_adapter_sdk.py``, a one-file ``nacra-adapter/1`` server with no
  dependencies (standard library, Python 3.9+). Copy it next to your adapter and run the adapter in
  the framework's own environment (``cp "$(python -c 'import nacra.sdk as s; print(s.SDK_PATH)')" .``).
* :data:`SCHEMA_DIR`: ``nacra/schemas/adapter/<method>.params.json`` and ``<method>.result.json``,
  JSON Schemas of each call's params and result, generated from the protocol's models
  (:func:`adapter_schemas`; ``tests/adapters/test_sdk.py`` keeps the files equal to them).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["SCHEMA_DIR", "SDK_PATH", "adapter_schemas", "write_schemas"]

SDK_PATH = Path(__file__).with_name("nacra_adapter_sdk.py")
SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas" / "adapter"


def adapter_schemas() -> dict[str, dict[str, Any]]:
    """``{"<method>.params.json" | "<method>.result.json": JSON Schema}`` from the protocol models
    (validation mode: what an adapter receives and what the worker accepts)."""
    from nacra.adapters.rpc import PARAM_MODELS, RESULT_MODELS

    out: dict[str, dict[str, Any]] = {}
    for kind, models in (("params", PARAM_MODELS), ("result", RESULT_MODELS)):
        for method, model in models.items():
            if model is None:
                continue
            schema = model.model_json_schema()
            schema["$id"] = f"nacra/schemas/adapter/{method}.{kind}.json"
            out[f"{method}.{kind}.json"] = schema
    return out


def write_schemas(directory: Path = SCHEMA_DIR) -> list[Path]:
    """Write :func:`adapter_schemas` to ``directory`` (the source tree's copy is checked in)."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, schema in sorted(adapter_schemas().items()):
        path = directory / name
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(path)
    return written
