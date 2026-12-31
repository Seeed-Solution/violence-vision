"""Shared Rockchip RKNN NPU core mask resolution, SoC guardrails, and runtime initialization."""
from __future__ import annotations

import numbers
import os
from pathlib import Path
from typing import Any

_KNOWN_SOCS = ("rk3588", "rk3576", "rv1126b")
_DEVICE_TREE_COMPATIBLE = Path("/proc/device-tree/compatible")
_SDK_NPU_CORE_ALL = 0xFFFF

_MASK_FORMAT_HINT = (
    "Use string core names ('auto', '0', '1', '2', '0_1'/'01', '0_1_2'/'012', 'all') "
    "or RKNN SDK integer bitmasks (0=AUTO, 1=CORE_0, 2=CORE_1, 3=CORE_0_1, 4=CORE_2, "
    "7=CORE_0_1_2, 65535=ALL). In YAML configs, quote core names like '0' or '0_1' "
    "so YAML does not parse them as bitmask integers."
)

_STRING_TOKENS: dict[str, str] = {
    "auto": "auto",
    "0": "0",
    "1": "1",
    "2": "2",
    "0_1": "0_1",
    "01": "0_1",
    "0_1_2": "0_1_2",
    "012": "0_1_2",
    "all": "all",
}

_INT_TOKENS: dict[int, str] = {
    0: "auto",
    1: "0",
    2: "1",
    3: "0_1",
    4: "2",
    7: "0_1_2",
}

_TOKEN_TO_ATTR: dict[str, tuple[str, int]] = {
    "auto": ("NPU_CORE_AUTO", 0),
    "0": ("NPU_CORE_0", 1),
    "1": ("NPU_CORE_1", 2),
    "2": ("NPU_CORE_2", 4),
    "0_1": ("NPU_CORE_0_1", 3),
    "0_1_2": ("NPU_CORE_0_1_2", 7),
}


def _match_exact_soc(raw: str) -> str | None:
    val = raw.strip().lower()
    if val in _KNOWN_SOCS:
        return val
    return None


def _match_compatible_soc(raw: str) -> str | None:
    val = raw.strip().lower()
    if not val:
        return None
    for name in _KNOWN_SOCS:
        if name in val:
            return name
    return None


def detect_rk_soc(soc: str | None = None) -> str:
    """Detect Rockchip SoC from explicit arg, RK_SOC env var, or device-tree compatible.

    Non-empty unknown values in explicit `soc` or `RK_SOC` raise `ValueError` (fail-fast)
    so typos never silently skip device-tree guardrails.
    """
    if soc is not None:
        cleaned = str(soc).strip()
        if cleaned:
            matched = _match_exact_soc(cleaned)
            if matched is None:
                raise ValueError(
                    f"Unsupported RK SoC value: {soc!r} (expected one of: {', '.join(_KNOWN_SOCS)})"
                )
            return matched

    env_soc = os.environ.get("RK_SOC", "").strip()
    if env_soc:
        matched = _match_exact_soc(env_soc)
        if matched is None:
            raise ValueError(
                f"Unsupported RK_SOC environment value: {env_soc!r} "
                f"(expected one of: {', '.join(_KNOWN_SOCS)})"
            )
        return matched

    if _DEVICE_TREE_COMPATIBLE.is_file():
        try:
            text = _DEVICE_TREE_COMPATIBLE.read_bytes().decode("utf-8", errors="ignore")
            matched = _match_compatible_soc(text)
            if matched is not None:
                return matched
        except OSError:
            pass
    return "unknown"


def _parse_mask_token(raw: Any, rknn_cls: Any = None) -> str:
    if isinstance(raw, bool):
        raise ValueError(f"RKNN core_mask cannot be bool: {raw!r}. {_MASK_FORMAT_HINT}")
    if isinstance(raw, numbers.Integral):
        val = int(raw)
        token = _INT_TOKENS.get(val)
        if token is not None:
            return token
        npu_all_attr = getattr(rknn_cls, "NPU_CORE_ALL", None) if rknn_cls is not None else None
        if val == _SDK_NPU_CORE_ALL or (
            isinstance(npu_all_attr, numbers.Integral)
            and not isinstance(npu_all_attr, bool)
            and val == int(npu_all_attr)
        ):
            return "all"
        raise ValueError(f"Unsupported RKNN core_mask bitmask: {val}. {_MASK_FORMAT_HINT}")
    if isinstance(raw, str):
        key = raw.strip().lower()
        token = _STRING_TOKENS.get(key)
        if token is None:
            raise ValueError(f"Unsupported RKNN core_mask string: {raw!r}. {_MASK_FORMAT_HINT}")
        return token
    raise ValueError(f"Unsupported RKNN core_mask value: {raw!r}. {_MASK_FORMAT_HINT}")


def _resolve_core_mask_for_soc(
    rknn_cls: Any,
    core_mask: int | str | None,
    resolved_soc: str,
) -> tuple[int | None, str]:
    if core_mask is not None:
        raw: Any = core_mask
    else:
        env_val = os.environ.get("RKNN_CORE_MASK", "").strip()
        raw = env_val if env_val else "auto"

    token = _parse_mask_token(raw, rknn_cls=rknn_cls)

    if resolved_soc == "rv1126b":
        if token in ("auto", "0"):
            return None, "single-core"
        raise ValueError(
            f"RKNN core_mask {raw!r} is not supported on single-core SoC rv1126b"
        )

    if resolved_soc == "rk3576":
        if token in ("2", "0_1_2"):
            raise ValueError(
                f"RKNN core_mask {raw!r} requests Core 2 which does not exist on 2-core SoC rk3576"
            )
        if token == "all":
            return int(getattr(rknn_cls, "NPU_CORE_0_1", 3)), "0_1"
        attr, default_val = _TOKEN_TO_ATTR[token]
        return int(getattr(rknn_cls, attr, default_val)), token

    # rk3588 (3-core) or unknown
    if token == "all":
        npu_all = getattr(rknn_cls, "NPU_CORE_ALL", None)
        if npu_all is not None:
            return int(npu_all), "all"
        return int(getattr(rknn_cls, "NPU_CORE_0_1_2", 7)), "0_1_2"

    attr, default_val = _TOKEN_TO_ATTR[token]
    return int(getattr(rknn_cls, attr, default_val)), token


def resolve_rknn_core_mask(
    rknn_cls: Any,
    core_mask: int | str | None = None,
    soc: str | None = None,
) -> tuple[int | None, str]:
    """Resolve RKNN NPU core mask and canonical label with SoC guardrails."""
    resolved_soc = detect_rk_soc(soc)
    return _resolve_core_mask_for_soc(rknn_cls, core_mask=core_mask, resolved_soc=resolved_soc)


def init_rknn_runtime(
    model_path: str,
    core_mask: int | str | None = None,
    soc: str | None = None,
    rknn_cls: Any = None,
) -> Any:
    """Load an RKNN model and initialize runtime with SoC-safe core_mask and leak-free cleanup."""
    if rknn_cls is None:
        from rknnlite.api import RKNNLite

        rknn_cls = RKNNLite

    resolved_soc = detect_rk_soc(soc)
    mask, label = _resolve_core_mask_for_soc(
        rknn_cls, core_mask=core_mask, resolved_soc=resolved_soc
    )

    rknn = rknn_cls()
    try:
        ret = rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn failed ({ret}) for {model_path}")
        ret = rknn.init_runtime() if mask is None else rknn.init_runtime(core_mask=mask)
        if ret != 0:
            raise RuntimeError(f"init_runtime failed ({ret}) for {model_path}")
    except Exception:
        try:
            rknn.release()
        except Exception:
            pass
        raise

    print(
        f"[rknn] loaded {model_path} core_mask={label}({mask}) soc={resolved_soc}",
        flush=True,
    )
    return rknn
