"""从环境变量创建模型客户端；不建设通用配置系统或插件机制。"""

from __future__ import annotations

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from pydantic import ValidationError

from evermind.core.types import ModelClient, ModelConfigError
from evermind.models.deepseek import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DeepSeekConfig,
    DeepSeekModel,
)

DEFAULT_TIMEOUT_SECONDS = 60.0


def create_model(
    *,
    env: Mapping[str, str] | None = None,
    load_env_file: bool = True,
) -> ModelClient:
    """根据环境变量创建 DeepSeek 模型客户端。

    必需变量：`DEEPSEEK_API_KEY`。
    可选变量：`DEEPSEEK_MODEL`（默认 `deepseek-chat`）、`DEEPSEEK_BASE_URL`、
    `DEEPSEEK_TIMEOUT_SECONDS`（默认 60 秒）。
    """
    if env is None:
        if load_env_file:
            load_dotenv(override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = env

    api_key = source.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ModelConfigError("缺少 DEEPSEEK_API_KEY；请在环境变量或 .env 中配置")

    timeout_raw = source.get("DEEPSEEK_TIMEOUT_SECONDS", "").strip()
    try:
        timeout_seconds = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT_SECONDS
    except ValueError as exc:
        raise ModelConfigError("DEEPSEEK_TIMEOUT_SECONDS 必须是数字") from exc

    try:
        config = DeepSeekConfig(
            api_key=api_key,
            model=(source.get("DEEPSEEK_MODEL") or DEFAULT_MODEL).strip(),
            base_url=(source.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).strip(),
            timeout_seconds=timeout_seconds,
        )
    except ValidationError as exc:
        raise ModelConfigError(
            "模型配置无效，请检查 DEEPSEEK_MODEL、DEEPSEEK_BASE_URL、DEEPSEEK_TIMEOUT_SECONDS"
        ) from exc
    return DeepSeekModel(config)
