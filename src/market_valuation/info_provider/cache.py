"""Small thread-safe in-memory TTL cache for data-provider calls.

Market data are public and change at most daily, so responses can be shared
across the whole process (CLI, batch, streamlit server). Values are returned
as copies, so callers can mutate them freely without corrupting the cache.
Exceptions are never cached.
"""

import copy
import functools
import inspect
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import pandas as pd

# Default time-to-live (seconds)
TTL_PRICES = 60 * 60  # historical prices: 1 hour
TTL_FUNDAMENTALS = 24 * 60 * 60  # statements, profile, search: 1 day

_registry_list: list = []


class TTLCache:
    def __init__(self, ttl_seconds: float, max_size: int = 512) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._store_dict: OrderedDict = OrderedDict()
        self._lock_obj = threading.Lock()

    def get(self, key: Any) -> tuple[bool, Any]:
        with self._lock_obj:
            item_tuple = self._store_dict.get(key)
            if item_tuple is None:
                return False, None
            expires_at, value = item_tuple
            if time.monotonic() >= expires_at:
                del self._store_dict[key]
                return False, None
            self._store_dict.move_to_end(key)
            return True, value

    def set(self, key: Any, value: Any) -> None:
        with self._lock_obj:
            self._store_dict[key] = (time.monotonic() + self.ttl_seconds, value)
            self._store_dict.move_to_end(key)
            while len(self._store_dict) > self.max_size:
                self._store_dict.popitem(last=False)

    def clear(self) -> None:
        with self._lock_obj:
            self._store_dict.clear()

    def __len__(self) -> int:
        with self._lock_obj:
            return len(self._store_dict)


def _copy_value(value: Any) -> Any:
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.copy(deep=True)
    return copy.deepcopy(value)


def ttl_cache(
    ttl_seconds: float,
    max_size: int = 512,
    copy_result: bool = True,
    cache_if: Callable[[Any], bool] | None = None,
):
    """Memoize a method/function for ``ttl_seconds``.

    The key is built from the positional and keyword arguments, excluding
    ``self`` for methods (the cache is shared by all instances).
    ``cache_if`` can reject results that must not be cached (e.g. error
    payloads returned instead of data).
    """

    def decorator(func: Callable) -> Callable:
        cache_obj = TTLCache(ttl_seconds, max_size)
        _registry_list.append(cache_obj)
        #: Bound methods: drop ``self``/``cls`` from the key so that all
        # instances share the cache (staticmethods and nested functions keep
        # every argument)
        param_list = list(inspect.signature(func).parameters)
        is_method = bool(param_list) and param_list[0] in ("self", "cls")

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key_args_tuple = args[1:] if is_method else args
            key_tuple = (key_args_tuple, tuple(sorted(kwargs.items())))
            hit, value = cache_obj.get(key_tuple)
            if not hit:
                value = func(*args, **kwargs)
                if cache_if is None or cache_if(value):
                    cache_obj.set(key_tuple, value)
            return _copy_value(value) if copy_result else value

        wrapper.cache_obj = cache_obj
        return wrapper

    return decorator


def clear_all_caches() -> None:
    """Empty every cache created with ``ttl_cache`` (e.g. on user refresh)."""
    for cache_obj in _registry_list:
        cache_obj.clear()
