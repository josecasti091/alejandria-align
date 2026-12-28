import numpy as np, unittest,zarr
from remote_store import RemotePreparedStore,LRU,pool,CHUNK,RAW_SIZE
class Fake:
    plan={'roi_h_w':[256,256]}
    calls=0
    def fetch(self,y,x):
        self.calls+=1
        a=np.arange(RAW_SIZE,dtype=np.uint32).reshape(CHUNK)
        return ((a+y*7+x*19)%256).astype(np.uint8).tobytes()
class Tests(unittest.TestCase):
    def test_pool(self):
        f=Fake();b=f.fetch(0,0)
        x=np.frombuffer(b,dtype=np.uint8).reshape(CHUNK)
        expected=np.rint(x[13:97].astype(np.float32).reshape(21,4,128,128).mean(1)).astype(np.uint8)
        np.testing.assert_array_equal(np.frombuffer(pool(b),np.uint8).reshape(21,128,128),expected)
    def test_cross_chunk(self):
        f=Fake();cache=LRU(4);a=zarr.open_array(RemotePreparedStore(f,cache),mode='r')
        ref=np.empty((21,256,256),np.uint8)
        for y in range(2):
            for x in range(2):ref[:,128*y:128*(y+1),128*x:128*(x+1)]=np.frombuffer(pool(f.fetch(y,x)),np.uint8).reshape(21,128,128)
        f.calls=0
        np.testing.assert_array_equal(a[1:18,64:192,64:192],ref[1:18,64:192,64:192]);self.assertEqual(f.calls,4)
        np.testing.assert_array_equal(a[3:20,64:192,64:192],ref[3:20,64:192,64:192]);self.assertEqual(f.calls,4)
        self.assertEqual(cache.stats['hits'],4)
    def test_readonly_bounds(self):
        f=Fake();cache=LRU(1);s=RemotePreparedStore(f,cache)
        with self.assertRaises(KeyError):s['0.2.0']
        with self.assertRaises(TypeError):s['0.0.0']=b'x'
        self.assertEqual(f.calls,0)
if __name__=='__main__':unittest.main()
