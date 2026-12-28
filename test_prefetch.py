import unittest,numpy as np
from threading import Lock
from prefetch_store import AsyncLRU
from remote_store import RAW_SIZE,pool
class Fake:
    def __init__(self):self.calls=[];self.lock=Lock()
    def fetch(self,y,x):
        with self.lock:self.calls.append((y,x))
        return bytes([y+x])*RAW_SIZE
class Test(unittest.TestCase):
    def test_dedup(self):
        f=Fake();c=AsyncLRU(f,capacity=4,workers=2,max_pending=2)
        c.schedule([(0,0),(0,0),(0,1),(0,2)])
        self.assertEqual(len(c.pending),2)
        a=c.get((0,0),lambda:pool(f.fetch(0,0)))
        self.assertEqual(a,pool(bytes(RAW_SIZE)))
        c.schedule([(0,0),(0,1),(0,2)])
        b=c.get((0,1),lambda:pool(f.fetch(0,1)))
        d=c.get((0,2),lambda:pool(f.fetch(0,2)))
        self.assertTrue(b[0]==1 and d[0]==2)
        c.finish();self.assertEqual(sorted(f.calls),[(0,0),(0,1),(0,2)])
        self.assertEqual(c.stats['prefetch_unused'],0)
if __name__=='__main__':unittest.main()
