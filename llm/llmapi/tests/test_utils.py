"""utils 模块单元测试"""
import pytest


def test_split_model_name_with_provider():
    from utils.text import split_model_name
    provider, model = split_model_name("openai/gpt-4o")
    assert provider == "openai"
    assert model == "gpt-4o"


def test_split_model_name_without_provider():
    from utils.text import split_model_name
    provider, model = split_model_name("gpt-4o")
    assert provider is None
    assert model == "gpt-4o"


def test_split_model_name_huggingface():
    from utils.text import split_model_name
    provider, model = split_model_name("huggingface/BAAI/bge-m3")
    assert provider == "huggingface"
    assert model == "BAAI/bge-m3"


def test_str_to_md5():
    from utils.text import str_to_md5
    result = str_to_md5("hello")
    assert len(result) == 32
    assert result == str_to_md5("hello")  # 幂等


def test_safe_literal_eval_list():
    from utils.text import safe_literal_eval
    result = safe_literal_eval('["a", "b", "c"]')
    assert result == ["a", "b", "c"]


def test_safe_literal_eval_failure():
    from utils.text import safe_literal_eval
    result = safe_literal_eval("not valid python")
    assert result == []


def test_cache_basic():
    from utils.cache import Cache
    cache = Cache(ttl=60)
    cache.set("key", "value")
    assert cache.get("key") == "value"
    cache.delete("key")
    assert cache.get("key") is None
