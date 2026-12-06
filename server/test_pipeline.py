"""Local smoke tests without GPU or downloaded model weights."""
import os, tempfile, unittest
from pathlib import Path
import numpy as np, soundfile as sf
os.environ['LYRIC_KEY']='smoke-test'
os.environ['LYRIC_DATA']=tempfile.mkdtemp(prefix='lyric-test-')
import main

class Pipeline(unittest.TestCase):
    def test_mix_untouched_and_delete(self):
        d=main.ROOT/'fixture';d.mkdir()
        n=main.SR*2; t=np.arange(n)/main.SR
        voc=np.repeat((.1*np.sin(2*np.pi*440*t))[:,None],2,axis=1).astype('float32')
        inst=np.repeat((.2*np.sin(2*np.pi*200*t))[:,None],2,axis=1).astype('float32')
        for k,x in [('vocals',voc),('instrumental',inst),('original',voc+inst)]: sf.write(d/(k+'.wav'),x,main.SR,subtype='FLOAT')
        main.update(d,state='ready',mode='mix',segments=[{'start':.5,'end':1.5,'text':'test'}],language='en')
        main.render_worker(d,['test']); got,sr=sf.read(d/'result.wav',dtype='float32'); self.assertEqual(sr,main.SR);self.assertLess(np.max(np.abs(got-(voc+inst))),4e-5)
        main.render_worker(d,['']);got,_=sf.read(d/'result.wav',dtype='float32'); self.assertLess(np.max(np.abs(got[:main.SR//2]-(voc+inst)[:main.SR//2])),4e-5);self.assertLess(np.max(np.abs(got[main.SR*3//4:main.SR] - inst[main.SR*3//4:main.SR])),4e-5);self.assertEqual(main.state(d)['state'],'done')
    def test_decode(self):
        d=main.ROOT/'decode';d.mkdir();x=np.zeros((8000,1),np.float32);sf.write(d/'input.wav',x,8000);main.decode(d/'input.wav',d/'output.wav');info=sf.info(d/'output.wav');self.assertEqual(info.samplerate,44100);self.assertEqual(info.channels,2)
if __name__=='__main__':unittest.main()
