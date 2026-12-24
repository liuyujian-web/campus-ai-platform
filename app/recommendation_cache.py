"""Process-local bounded LRU with fixed insertion TTL and detached values."""
from collections import OrderedDict
from collections.abc import MutableMapping
from copy import deepcopy
import math
import os
from threading import RLock
import time


class RecommendationCache(MutableMapping):
    def __init__(self,max_entries=256,ttl_seconds=60.,*,clock=time.monotonic):
        if type(max_entries) is not int or not 1<=max_entries<=4096:
            raise ValueError('Invalid recommendation cache capacity.')
        if (type(ttl_seconds) not in (int,float) or not math.isfinite(ttl_seconds)
                or not 0<ttl_seconds<=3600):
            raise ValueError('Invalid recommendation cache TTL.')
        self._max_entries,self._ttl_seconds = max_entries,float(ttl_seconds)
        self._clock,self._entries,self._lock = clock,OrderedDict(),RLock()
        self._counts = {name:0 for name in ('hits','misses','sets','evictions','expirations',
                                           'invalidations','invalidated_entries','generation')}
        self._last_invalidation = 'none'
        self._content_version = None

    @classmethod
    def from_env(cls):
        try:
            return cls(max_entries=int(os.getenv('RECOMMEND_CACHE_MAX_ENTRIES','256')),
                       ttl_seconds=float(os.getenv('RECOMMEND_CACHE_TTL_SECONDS','60')))
        except (ValueError,TypeError,OverflowError):
            raise ValueError('Invalid recommendation cache environment configuration.') from None

    def _expire(self,now):
        expired = [key for key,(deadline,_) in self._entries.items() if now>=deadline]
        for key in expired:
            del self._entries[key]
        self._counts['expirations']+=len(expired)

    def __getitem__(self,key):
        with self._lock:
            self._expire(self._clock())
            if key not in self._entries:
                self._counts['misses']+=1
                raise KeyError(key)
            value = deepcopy(self._entries[key][1])
            self._entries.move_to_end(key)
            self._counts['hits']+=1
            return value

    def __setitem__(self,key,value):
        if type(key) is not str or not key or type(value) is not list:
            raise ValueError('Cache requires a nonempty string key and a result list.')
        detached = deepcopy(value)
        with self._lock:
            now = self._clock()
            self._expire(now)
            self._entries[key]=(now+self._ttl_seconds,detached)
            self._entries.move_to_end(key)
            self._counts['sets']+=1
            if len(self._entries)>self._max_entries:
                self._entries.popitem(last=False)
                self._counts['evictions']+=1

    def __delitem__(self,key):
        with self._lock:
            self._expire(self._clock())
            del self._entries[key]

    def __contains__(self,key):
        with self._lock:
            self._expire(self._clock())
            return key in self._entries

    def __iter__(self):
        with self._lock:
            self._expire(self._clock())
            return iter(tuple(self._entries))

    def __len__(self):
        with self._lock:
            self._expire(self._clock())
            return len(self._entries)

    def clear(self):
        self.invalidate('manual')

    def invalidate(self,reason):
        if reason not in ('manual','publication','model_refresh','content_revision'):
            raise ValueError('Unknown cache invalidation reason.')
        with self._lock:
            self._expire(self._clock())
            self._counts['invalidated_entries']+=len(self._entries)
            self._entries.clear()
            self._counts['invalidations']+=1
            self._counts['generation']+=1
            self._last_invalidation=reason
            if reason=='publication':
                # No read after commit: a failed follow-up read must not turn a
                # persisted publication into a reported failure.
                self._content_version=None

    def synchronize_content_version(self,version):
        if (type(version) is not tuple or len(version)!=2 or type(version[0]) is not str
                or len(version[0])!=32 or type(version[1]) is not int or version[1]<0):
            raise ValueError('Invalid publication content version.')
        with self._lock:
            if version!=self._content_version:
                if self._content_version is not None or self._entries:
                    self.invalidate('content_revision')
                self._content_version=version

    def snapshot(self):
        with self._lock:
            self._expire(self._clock())
            return {'policy':'lru_fixed_ttl_v1','max_entries':self._max_entries,
                    'ttl_seconds':self._ttl_seconds,'size':len(self._entries),
                    **self._counts,'last_invalidation':self._last_invalidation,
                    'content_revision':None if self._content_version is None else self._content_version[1]}
