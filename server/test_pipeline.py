"""Local smoke tests without GPU or downloaded model weights."""
import os, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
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

    def test_retries_unintelligible_edit_and_preserves_original_if_it_still_fails(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            t = np.arange(main.SR * 3) / main.SR
            vocal = np.repeat((.12 * np.sin(2 * np.pi * 440 * t))[:, None], 2, axis=1)
            backing = np.repeat((.08 * np.sin(2 * np.pi * 220 * t))[:, None], 2, axis=1)
            original = vocal + backing
            for filename, channels in (
                ('vocals.wav', vocal), ('instrumental.wav', backing), ('original.wav', original),
            ):
                sf.write(d / filename, channels, main.SR, subtype='FLOAT')
            segments = [
                {'start': .5, 'end': 1.5, 'text': '반짝반짝 작은 별'},
                {'start': 1.6, 'end': 2.6, 'text': '아름답게 비치네'},
            ]
            main.update(d, state='ready', mode='mix', segments=segments, language='ko')
            requested = ['하얀하얀 작은 꽃', segments[1]['text']]
            attempts = []

            def fake_editor(editor, reference, work, text, language, *, source, window, retry):
                attempts.append((text, window, retry))
                samples, rate = sf.read(source or reference)
                output = work / 'edit0.wav'
                sf.write(output, samples * .8, rate, subtype='FLOAT')
                return output

            verifier = SimpleNamespace(transcribe=lambda *_, **__: ([SimpleNamespace(
                text='반짝반짝 작은 별',
            )], None))
            with patch.object(main, 'find_editor', return_value=('test', 'models')), \
                 patch.object(main, 'load_transcriber', return_value=verifier), \
                 patch.object(main, 'edit_vocals', side_effect=fake_editor):
                main.render_worker(d, requested)
                self.assertEqual(len(attempts), 2)
                self.assertIn(segments[1]['text'], attempts[-1][0])
                self.assertEqual(main.state(d)['failed_segments'], [1])
                self.assertEqual(main.state(d)['applied_lyrics'][0], segments[0]['text'])
                got, _ = sf.read(d / 'result.wav')
                np.testing.assert_allclose(got, original, atol=4e-5)

                verifier.transcribe = lambda *_, **__: ([SimpleNamespace(text=requested[0])], None)
                main.render_worker(d, requested)
                self.assertEqual(main.state(d)['failed_segments'], [])
                self.assertEqual(main.state(d)['applied_lyrics'], requested)
                got, _ = sf.read(d / 'result.wav')
                np.testing.assert_allclose(got[:main.SR // 2], original[:main.SR // 2], atol=4e-5)

if __name__=='__main__':unittest.main()
