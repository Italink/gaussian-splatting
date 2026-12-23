import hashlib
import json
from typing import Any

REQUEST_SCHEMA = "gosmos-urban-train-request/v3"
ASSET_REQUEST_SCHEMA = "gosmos-asset-train-request/v1"
CAPABILITIES_SCHEMA = "gosmos-trainer-capabilities/v3"
EVENT_SCHEMA = "gosmos-trainer-event/v1"
ASSET_EVENT_SCHEMA = "gosmos-asset-train-event/v1"
ASSET_SUMMARY_SCHEMA = "gosmos-asset-train-summary/v1"
DATASET_SCHEMA = "gosmos-urban-capture/v3"
ASSET_DATASET_SCHEMA = "gosmos-asset-capture/v1"
RASTERIZER_CONTRACT = "gosmos-urban-raster/v3"
OUTPUT_PROFILE = "gosmos-standard-3dgs-ply/v1"


class ContractError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest().upper()
