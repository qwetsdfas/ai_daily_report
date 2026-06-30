import threading
import time
from collections import OrderedDict


CACHE = OrderedDict()
TTL = 300  # 5分钟缓存
MAX_ITEMS = 2000
_LOCK = threading.Lock()


def get_cache(key):
    now = time.time()
    with _LOCK:
        item = CACHE.get(key)
        if not item:
            return None
        data, ts = item
        if now - ts >= TTL:
            CACHE.pop(key, None)
            return None
        CACHE.move_to_end(key)
        return data


def set_cache(key, value):
    now = time.time()
    with _LOCK:
        CACHE[key] = (value, now)
        CACHE.move_to_end(key)
        while len(CACHE) > MAX_ITEMS:
            CACHE.popitem(last=False)
