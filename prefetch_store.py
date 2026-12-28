"""Bounded read-ahead for already prepared chunks, with no change to model inputs.
Future workers read exact authorized native bytes; caller consumes normal map cache.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import threading
from remote_store import LRU,Fetcher,pool,PREP_SIZE
class ParallelFetcher:
    def __init__(self,plan,expected,max_requests=300):
        self.plan=plan;self.expected=expected;self.limit=max_requests
        self.lock=threading.Lock();self.local=threading.local();self.fetchers=[];self.started=0
    def fetch(self,y,x):
        with self.lock:
            self.started+=1
            if self.started>self.limit:raise RuntimeError('request cap')
            if not hasattr(self.local,'fetcher'):
                self.local.fetcher=Fetcher(self.plan,dict(self.expected),self.limit);self.fetchers.append(self.local.fetcher)
        return self.local.fetcher.fetch(y,x)
    def summary(self):
        metrics=Counter();receipts=[]
        for f in self.fetchers:metrics.update(f.metrics);receipts.extend(f.receipts);f.session.close()
        return dict(metrics),receipts
class AsyncLRU(LRU):
    def __init__(self,fetcher,capacity=16,workers=2,max_pending=4):
        super().__init__(capacity);self.fetcher=fetcher;self.executor=ThreadPoolExecutor(max_workers=workers);self.pending={};self.max_pending=max_pending
    def schedule(self,keys):
        for key in keys:
            if key in self.items or key in self.pending:continue
            if len(self.pending)>=self.max_pending:break
            y,x=key;self.pending[key]=self.executor.submit(lambda y=y,x=x:pool(self.fetcher.fetch(y,x)))
            self.stats['prefetch_submitted']+=1;self.stats['peak_pending']=max(self.stats['peak_pending'],len(self.pending))
    def get(self,key,make):
        if key in self.items:return super().get(key,make)
        if key in self.pending:
            future=self.pending.pop(key)
            self.stats['prefetch_used']+=1
            return super().get(key,future.result)
        self.stats['synchronous']+=1
        return super().get(key,make)
    def finish(self):
        self.executor.shutdown(wait=True)
        for future in self.pending.values():future.result()
        self.stats['prefetch_unused']=len(self.pending);self.pending.clear()
