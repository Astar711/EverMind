"""模型工厂的配置校验测试（不访问网络）。"""

import pytest

from evermind.core.types import ModelClient, ModelConfigError
from evermind.models import DeepSeekModel, create_model


def test_create_model_from_environment() -> None:
    model = create_model(env={"DEEPSEEK_API_KEY": "sk-test"}, load_env_file=False)

    assert isinstance(model, DeepSeekModel)
    assert isinstance(model, ModelClient)
    assert model.config.model == "deepseek-chat"
    assert model.config.base_url == "https://api.deepseek.com"
    assert model.config.timeout_seconds == 60.0
    assert "sk-test" not in repr(model.config)
    assert "sk-test" not in str(model.config)


def test_create_model_applies_optional_environment() -> None:
    env = {
        "DEEPSEEK_API_KEY": "sk-test",
        "DEEPSEEK_MODEL": "deepseek-reasoner",
        "DEEPSEEK_BASE_URL": "https://example.test/v1",
        "DEEPSEEK_TIMEOUT_SECONDS": "12.5",
    }

    model = create_model(env=env, load_env_file=False)

    assert isinstance(model, DeepSeekModel)
    assert model.config.model == "deepseek-reasoner"
    assert model.config.base_url == "https://example.test/v1"
    assert model.config.timeout_seconds == 12.5


@pytest.mark.parametrize("env", [{}, {"DEEPSEEK_API_KEY": "   "}])
def test_missing_api_key_raises(env: dict[str, str]) -> None:
    with pytest.raises(ModelConfigError):
        create_model(env=env, load_env_file=False)


@pytest.mark.parametrize("value", ["abc", "0", "-1"])
def test_invalid_timeout_raises_without_echoing_api_key(value: str) -> None:
    env = {"DEEPSEEK_API_KEY": "sk-secret", "DEEPSEEK_TIMEOUT_SECONDS": value}

    with pytest.raises(ModelConfigError) as exc_info:
        create_model(env=env, load_env_file=False)

    assert "sk-secret" not in str(exc_info.value)
