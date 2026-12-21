"""Tests for dimswe/ml/jax_setup.py: the persistent JAX compilation cache settings.

compilation_cache_dir is a pure function of the environment; configure_compilation_cache is
checked with a fake jax module, so neither JAX nor a compiler is needed. The dimswe package
imports Firedrake, so these are skipped without it.
"""

import os
from types import SimpleNamespace

import pytest

pytest.importorskip("firedrake")

from dimswe.ml.jax_setup import compilation_cache_dir, configure_compilation_cache  # noqa: E402


class FakeConfig:
    """Stands in for jax.config: attributes plus the update() calls made."""

    def __init__(self, cache_dir=None):
        """Start with JAX's defaults, or a cache directory the user already set."""
        self.jax_compilation_cache_dir = cache_dir
        self.jax_persistent_cache_min_compile_time_secs = 1.0
        self.updates = []

    def update(self, name, value):
        """Record and apply a configuration update."""
        self.updates.append((name, value))
        setattr(self, name, value)


def fake_jax(cache_dir=None):
    """A module-like object with a FakeConfig."""
    return SimpleNamespace(config=FakeConfig(cache_dir))


def test_cache_dir_defaults_to_the_user_cache(tmp_path):
    """Without settings the cache is under XDG_CACHE_HOME, or ~/.cache without it."""
    assert compilation_cache_dir({"XDG_CACHE_HOME": str(tmp_path)}) == os.path.join(str(tmp_path), "dimswe", "jax")
    expected = os.path.join(os.path.expanduser("~"), ".cache", "dimswe", "jax")
    assert compilation_cache_dir({}) == expected
    assert compilation_cache_dir({"DIMSWE_JAX_COMPILATION_CACHE": "  "}) == expected


def test_cache_dir_setting_and_switch_off(tmp_path):
    """DIMSWE_JAX_COMPILATION_CACHE names the directory, or switches the cache off."""
    assert compilation_cache_dir({"DIMSWE_JAX_COMPILATION_CACHE": str(tmp_path)}) == str(tmp_path)
    assert compilation_cache_dir({"DIMSWE_JAX_COMPILATION_CACHE": "~/jaxcache"}) == os.path.expanduser("~/jaxcache")
    for off in ("0", "off", "OFF", "false", "no"):
        assert compilation_cache_dir({"DIMSWE_JAX_COMPILATION_CACHE": off}) is None


def test_configure_sets_directory_and_caches_every_program(tmp_path):
    """The directory is set, and the minimum compile time drops to 0 unless the user set one."""
    jax = fake_jax()
    environ = {"DIMSWE_JAX_COMPILATION_CACHE": str(tmp_path)}
    assert configure_compilation_cache(jax, environ) == str(tmp_path)
    assert jax.config.jax_compilation_cache_dir == str(tmp_path)
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
    # idempotent: a second call keeps the directory and changes nothing
    updates = list(jax.config.updates)
    assert configure_compilation_cache(jax, environ) == str(tmp_path)
    assert jax.config.updates == updates

    jax = fake_jax()
    environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "2"
    configure_compilation_cache(jax, environ)
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 1.0


def test_configure_keeps_users_cache_and_respects_off(tmp_path):
    """A cache directory the user gave JAX wins; switched off, nothing is configured."""
    jax = fake_jax(cache_dir="/user/cache")
    assert configure_compilation_cache(jax, {"DIMSWE_JAX_COMPILATION_CACHE": str(tmp_path)}) == "/user/cache"
    assert jax.config.updates == []
    jax = fake_jax()
    assert configure_compilation_cache(jax, {"DIMSWE_JAX_COMPILATION_CACHE": "0"}) is None
    assert jax.config.updates == [] and jax.config.jax_compilation_cache_dir is None
