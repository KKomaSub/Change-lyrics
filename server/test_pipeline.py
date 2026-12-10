"""Local smoke tests without GPU or downloaded model weights."""
import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np, soundfile as sf
os.environ['LYRIC_KEY']='smoke-test'
os.environ['LYRIC_DATA']=tempfile.mkdtemp(prefix='lyric-test-')
import main
from korean_guide import english_parts
from rhythm import articulate_timing, snap_onsets

class Pipeline(unittest.TestCase):
    def test_overlap_retains_period_and_varies_the_sustained_vowel(self):
        from phrase_detail import overlap_vowel_cycles

        source_clock = np.linspace(-30, 0, 4801)
        clock = np.arange(8000) / 120
        shape = lambda phase, tone: .1 * (np.sin(2 * np.pi * phase) + tone * np.cos(4 * np.pi * phase))
        natural = np.repeat(shape(source_clock, .27 + .15 * np.sin(source_clock / 5))[:, None], 2, axis=1)
        template = np.repeat(shape(clock, .22)[:, None], 2, axis=1)
        result = overlap_vowel_cycles(clock, source_clock, natural, template)

        np.testing.assert_array_equal(result[0], template[0])
        self.assertGreater(float(np.max(abs(result - template))), .005)
        left, right = result[3000:-120, 0], result[3120:, 0]
        self.assertGreater(float(np.corrcoef(left, right)[0, 1]), .98)
        self.assertIs(overlap_vowel_cycles(clock, source_clock[-500:], natural[-500:], template), template)

    def test_sustained_color_varies_only_during_the_extended_vowel(self):
        from edge_detail import vary_held_vowel

        rate = main.SR
        time = np.arange(rate) / rate
        contour = np.where(time < .4, .2 + .8 * np.clip((time - .32) / .08, 0, 1), .4)
        voice = .17 * (np.sin(2 * np.pi * 420 * time) + contour * np.sin(2 * np.pi * 2100 * time))
        voice = np.tile(voice[:, None], (1, 2)).astype('float32')
        result = vary_held_vowel(voice, rate, .315, .4, .86)

        np.testing.assert_array_equal(voice[:round(.4 * rate)], result[:round(.4 * rate)])
        np.testing.assert_array_equal(voice[round(.86 * rate):], result[round(.86 * rate):])
        self.assertGreater(float(np.max(abs(voice - result))), .002)

    def test_english_attack_taper_preserves_samples_outside_opening(self):
        from edge_detail import soften_opening_attack

        rate = main.SR
        time = np.arange(rate) / rate
        ticks = np.arange(0, 1.005, .005)
        notes = np.where((ticks >= .090) & (ticks < .92), 295., 0.)
        tone = np.sin(2 * np.pi * 295 * time)[:, None].repeat(2, axis=1)
        guide = tone * (.12 * np.clip((time - .075) / .036, 0, 1))[:, None]
        voice = guide * (1. + 1.7 * np.exp(-.5 * ((time - .094) / .009) ** 2))[:, None]
        with patch('edge_detail.fundamental', return_value=(notes, ticks)):
            result = soften_opening_attack(voice, guide, rate)

        self.assertLess(float(np.max(abs(result[round(.084 * rate):round(.109 * rate)]))),
                        float(np.max(abs(voice[round(.084 * rate):round(.109 * rate)]))))
        np.testing.assert_array_equal(voice[:round(.071 * rate)], result[:round(.071 * rate)])
        np.testing.assert_array_equal(voice[round(.135 * rate):], result[round(.135 * rate):])

    def test_final_open_hangul_vowel_reaches_its_note_without_covering_next_entrance(self):
        from phrase_detail import ends_in_open_hangul, sustain_final_vowel

        rate = main.SR
        time = np.arange(2 * rate) / rate
        ticks = np.arange(0, 2, .005)
        sung_pitch = np.where((ticks >= .90) & (ticks < 1.40), 220, 0)
        reference_pitch = np.where((ticks >= .90) & (ticks < 1.80), 220, 0)
        reference_pitch[ticks >= 1.87] = 330
        note = .1 * np.sin(2 * np.pi * 220 * time)
        vocal = np.tile((note * ((time >= .90) & (time < 1.40)))[:, None], (1, 2))
        reference = np.tile((note * ((time >= .90) & (time < 1.80)))[:, None], (1, 2))
        with patch('phrase_detail.fundamental', side_effect=[(sung_pitch, ticks),
                   (reference_pitch, ticks), (sung_pitch, ticks)]):
            result, end = sustain_final_vowel(vocal, vocal, reference, rate)

        self.assertTrue(ends_in_open_hangul('갈게!'))
        self.assertFalse(ends_in_open_hangul('늦게 가면'))
        np.testing.assert_array_equal(result[:round(1.37 * rate)], vocal[:round(1.37 * rate)])
        self.assertGreater(np.sqrt(np.mean(result[round(1.50 * rate):round(1.70 * rate)] ** 2)), .04)
        np.testing.assert_array_equal(result[round(1.80 * rate):], vocal[round(1.80 * rate):])
        self.assertAlmostEqual(end / rate, 1.865, delta=1 / rate)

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

    def test_mix_with_excess_peaks_is_scaled_without_hard_clipping(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            audio = np.array([[-1.4, 0.4], [-1.1, 1.3], [0.3, -0.1]], dtype=np.float32)
            for name, signal in (('original.wav', audio), ('vocals.wav', audio / 2),
                                 ('instrumental.wav', audio / 2)):
                sf.write(d / name, signal, main.SR, subtype='FLOAT')
            main.update(d, state='ready', mode='mix', segments=[], language='ko')
            main.render_worker(d, [])
            result, _ = sf.read(d / 'result.wav')
            np.testing.assert_allclose(result, audio * (.98 / 1.4), atol=4e-5)
            self.assertIn('클리핑 방지', main.state(d)['message'])

    def test_guided_mix_raises_masked_vocals_by_at_most_four_db(self):
        vocal = np.full((main.SR, 2), .1, dtype=np.float32)
        backing = np.full_like(vocal, .25)
        np.testing.assert_allclose(main.balance_guided_vocals(vocal, backing), vocal * 10 ** .2)
        np.testing.assert_array_equal(main.balance_guided_vocals(vocal, backing * .2), vocal)

    def test_guided_mix_brings_out_diction_in_the_presence_band(self):
        t = np.arange(main.SR) / main.SR
        fundamental = .12 * np.sin(2 * np.pi * 240 * t)
        diction = .015 * np.sin(2 * np.pi * 2800 * t)
        vocal = np.repeat((fundamental + diction)[:, None], 2, axis=1).astype(np.float32)
        music = np.roll(vocal, 100, axis=0).copy()
        original_music = music.copy()

        mixed_vocal = main.balance_guided_vocals(vocal, music)
        interior = slice(main.SR // 10, -main.SR // 10)
        observed = np.abs(np.fft.rfft(mixed_vocal[interior, 0]))
        dry = np.abs(np.fft.rfft(vocal[interior, 0]))
        low_bin, diction_bin = 192, 2240
        self.assertAlmostEqual(observed[low_bin] / dry[low_bin], 1.0, delta=.01)
        self.assertGreater(observed[diction_bin] / dry[diction_bin], 1.22)
        self.assertLess(observed[diction_bin] / dry[diction_bin], 1.27)
        np.testing.assert_array_equal(music, original_music)
        np.testing.assert_array_equal(main.balance_guided_vocals(vocal, np.zeros_like(music)), vocal)
        np.testing.assert_allclose(main.balance_guided_vocals(vocal, music * 4), vocal * 10 ** .2)

    def test_english_edit_of_korean_line_uses_english_guide_and_verification(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            t = np.arange(main.SR * 2) / main.SR
            vocal = np.tile((.1 * np.sin(2 * np.pi * 220 * t))[:, None], (1, 2))
            sf.write(d / 'vocals.wav', vocal, main.SR, subtype='FLOAT')
            sf.write(d / 'instrumental.wav', np.zeros_like(vocal), main.SR, subtype='FLOAT')
            segments = [{'start': 0, 'end': 2, 'text': '어디까지 가나요'}]
            main.update(d, state='ready', mode='split', segments=segments, language='ko')
            wanted = "I don't want to do homework"
            real_run = main.run

            def run_guide(*args, **kwargs):
                if Path(args[1]).name == 'korean_guide.py':
                    self.assertEqual(args[-2], 'en')
                    self.assertEqual(args[-1].read_text(), segments[0]['text'])
                    self.assertEqual(args[4].read_text(), wanted)
                    sf.write(args[3], vocal, main.SR, subtype='FLOAT')
                    sf.write(args[3].with_stem('guide-standard'), -vocal, main.SR, subtype='FLOAT')
                else:
                    real_run(*args, **kwargs)

            with patch.object(main, 'GUIDE_MODELS', str(d)), \
                    patch.object(main, 'find_editor', return_value=('ace', d)), \
                    patch.object(main, 'edit_vocals') as ace, \
                    patch.object(main, 'run', side_effect=run_guide), \
                    patch.object(main, 'recognize_candidate', return_value=wanted) as recognize:
                main.render_worker(d, [wanted])
                self.assertEqual(recognize.call_args.args[1], 'en')
                self.assertEqual(recognize.call_count, 1)
                ace.assert_not_called()
            self.assertEqual(main.state(d)['guided_segments'], [1])
            self.assertEqual(main.state(d)['failed_segments'], [])

    def test_hangul_edit_can_use_native_guide_without_ace_on_an_english_song(self):
        from fastapi.testclient import TestClient

        wanted = '오늘은 늦게 갈게'
        original = 'Where are you going'
        time = np.arange(main.SR) / main.SR
        vocal = (.14 * np.sin(2 * np.pi * 210 * time))[:, None].repeat(2, axis=1)
        with TestClient(main.app, headers={'Authorization': 'Bearer smoke-test'}) as client, \
                patch.object(main, 'find_editor', return_value=None), \
                patch.object(main, 'SINGER_MODELS', None), \
                patch.object(main, 'GUIDE_MODELS', 'installed'), \
                patch.object(main, 'pool') as pool:
            response = client.post('/jobs', json={'mode': 'split', 'authorized': True})
            job = response.json()['id']
            directory = main.folder(job)
            sf.write(directory / 'vocals.wav', vocal, main.SR, subtype='FLOAT')
            sf.write(directory / 'instrumental.wav', vocal * 0, main.SR, subtype='FLOAT')
            main.update(directory, state='ready', language='en',
                        segments=[{'start': 0, 'end': 1, 'text': original}])
            response = client.post(f'/jobs/{job}/render', json={'lyrics': [wanted]})
            self.assertEqual(response.status_code, 200)
            pool.submit.assert_called_once_with(main.guarded, directory, main.render_worker, [wanted])

            run = main.run

            def native(*args, **kwargs):
                if args[0] == 'ffmpeg':
                    return run(*args, **kwargs)
                self.assertEqual(args[-2], 'ko')
                self.assertEqual(args[4].read_text(encoding='utf-8'), wanted)
                sf.write(args[3].with_stem('guide-native-timed-0'), vocal, main.SR, subtype='FLOAT')

            with patch.object(main, 'load_transcriber'), patch.object(main, 'run', side_effect=native), \
                    patch.object(main, 'sung_transcript', return_value=wanted) as verify:
                main.render_worker(directory, [wanted])
                self.assertGreaterEqual(verify.call_count, 2)
                self.assertTrue(all(call.args[2] == 'ko' for call in verify.call_args_list))
            self.assertEqual(main.state(directory)['applied_lyrics'], [wanted])
            self.assertEqual(main.state(directory)['failed_segments'], [])

    def test_expressive_pitch_keeps_a_glide_and_rejects_a_single_tracking_spike(self):
        from harmonic_vocal import expressive_pitch

        frames = np.arange(160)
        glide = 210 * 2 ** (frames / 210)
        reference = glide * 2 ** (.038 * np.sin(2 * np.pi * frames / 34))
        observed = reference.copy()
        observed[75] *= 1.14
        guide = glide.copy()
        guide[111:119] = 0.
        shared = guide > 65
        result = expressive_pitch(guide, observed, shared)
        self.assertLess(abs(np.log2(result[75] / reference[75])), .012)
        np.testing.assert_allclose(result[23:65], reference[23:65], rtol=.004)
        self.assertTrue(np.all(result[111:119] == 0))

    def test_phase_alignment_corrects_cancellation_only_near_a_bad_voiced_join(self):
        from harmonic_vocal import align_rebuilt_edges

        rate = 24000
        time = np.arange(rate) / rate
        guide = .15 * np.sin(2 * np.pi * 220 * time)
        synthetic = -guide
        blend = np.clip((time - .44) / .020, 0., 1.)
        ticks = np.arange(201) * .005
        intended = np.full_like(ticks, 220.)
        unstable = intended.copy()
        unstable[90] = 320.
        preview = guide + blend * (synthetic - guide)
        with patch('harmonic_vocal.fundamental', return_value=(unstable, ticks)):
            aligned = align_rebuilt_edges(synthetic, guide, blend, intended, ticks, rate)
        result = guide + blend * (aligned - guide)
        affected = slice(round(.447 * rate), round(.453 * rate))
        self.assertGreater(np.linalg.norm(result[affected]), 2 * np.linalg.norm(preview[affected]))
        np.testing.assert_array_equal(result[:round(.40 * rate)], preview[:round(.40 * rate)])
        np.testing.assert_array_equal(result[round(.50 * rate):], preview[round(.50 * rate):])

    def test_korean_export_checks_the_rendered_lead_only_when_it_is_audible(self):
        time = np.arange(main.SR) / main.SR
        voice = (.2 * np.sin(2 * np.pi * 1900 * time))[:, None].repeat(2, axis=1)
        backing = (.1 * np.sin(2 * np.pi * 3350 * time))[:, None].repeat(2, axis=1)
        wanted = '오늘은 늦게 갈게'
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(main, 'recognize_candidate', side_effect=['늦게', wanted, '늦게']) as decode:
            directory = Path(directory)
            self.assertTrue(main.exported_line_matches(
                voice + backing, .7, directory, wanted, 'ko', accompaniment=backing,
            ))
            lead, _ = sf.read(directory / 'export-lead.wav')
            np.testing.assert_allclose(lead, .7 * voice, atol=4e-5)
            self.assertFalse(main.exported_line_matches(
                .1 * voice + backing, .7, directory, wanted, 'ko', accompaniment=backing,
            ))
            self.assertEqual(decode.call_count, 3)

    def test_guided_edit_chooses_the_take_with_more_intelligible_lyrics(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            t = np.arange(main.SR) / main.SR
            vocal = np.tile((.1 * np.sin(2 * np.pi * 220 * t))[:, None], (1, 2))
            wanted = "I don't want to do homework"
            original = '어디까지 가나요'
            real_run = main.run

            def run_guide(*args, **kwargs):
                if Path(args[1]).name == 'korean_guide.py':
                    sf.write(args[3], vocal, main.SR, subtype='FLOAT')
                    sf.write(args[3].with_stem('guide-standard'), -vocal, main.SR, subtype='FLOAT')
                else:
                    real_run(*args, **kwargs)

            with patch.object(main, 'run', side_effect=run_guide), \
                    patch.object(main, 'recognize_candidate',
                                 side_effect=["I don't want to work", wanted]) as recognize:
                replacement = main.guided_vocals(vocal, wanted, original, 'en', d)
                self.assertEqual(recognize.call_count, 2)
            np.testing.assert_allclose(replacement, -vocal, atol=4e-5)

    def test_short_english_words_keep_their_boundaries_and_punctuation(self):
        self.assertEqual(english_parts("I don't want to do homework"), (
            ["I don't want", "to", "do", "homework"],
            ["I don't want", "to do", "homework"],
        ))
        self.assertEqual(english_parts("We need to go, to run!"), (
            ["We need", "to", "go,", "to", "run!"],
            ["We need", "to go,", "to run!"],
        ))

    def test_short_word_guide_prefers_lyrics_that_survive_the_mix(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            t = np.arange(main.SR) / main.SR
            vocal = np.tile((.1 * np.sin(2 * np.pi * 220 * t))[:, None], (1, 2))
            backing = np.tile((.08 * np.sin(2 * np.pi * 160 * t))[:, None], (1, 2))
            separate, paired = d / 'separate.wav', d / 'paired.wav'
            sf.write(separate, vocal, main.SR, subtype='FLOAT')
            sf.write(paired, -vocal, main.SR, subtype='FLOAT')
            wanted = "I don't want to do homework"

            original_mix = vocal + backing + .02
            heard = iter(["I don't want to work", wanted, wanted])
            analyzed = []

            def recognize_mix(path, *args):
                samples, _ = sf.read(path)
                analyzed.append(samples)
                return next(heard)

            with patch.object(main, 'recognize_candidate', side_effect=recognize_mix) as recognize:
                replacement = main.choose_english_guide(
                    (separate, paired), d, vocal, backing, wanted, '어디까지 가나요', original_mix,
                )
                self.assertEqual(recognize.call_count, 3)
            np.testing.assert_allclose(replacement, -vocal, atol=4e-5)
            for samples in analyzed[:2]:
                np.testing.assert_allclose(samples[[0, -1]], original_mix[[0, -1]], atol=4e-5)

    def test_quiet_english_guide_matches_the_reference_before_the_mix(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            t = np.arange(main.SR) / main.SR
            vocal = np.tile((.3 * np.sin(2 * np.pi * 330 * t))[:, None], (1, 2))
            path = d / 'guide.wav'
            sf.write(path, vocal / 6, main.SR, subtype='FLOAT')
            candidate = main.prepare_vocals(path, d, vocal, match_reference_level=True)
            np.testing.assert_allclose(candidate, vocal, atol=4e-5)

    def test_english_onset_peak_does_not_lower_the_entire_phrase(self):
        t = np.arange(main.SR) / main.SR
        reference = np.tile((.5 * np.sin(2 * np.pi * 300 * t))[:, None], (1, 2))
        vocal = reference.copy()
        vocal[4000] = [2, -2]
        limited = main.limit_guide_transients(vocal, reference)
        self.assertLessEqual(np.max(np.abs(limited)), np.max(np.abs(reference)))
        np.testing.assert_allclose(limited[8000:], reference[8000:], rtol=0, atol=1e-12)

    def test_vocal_rhythm_uses_ordered_distinct_onsets(self):
        rough = np.array([.45, .9, 1.42])
        peaks = np.array([.48, .59, 1.14, 1.285, 1.73, 1.875])
        salience = np.array([.11, .75, .94, .14, .73, .13])
        np.testing.assert_array_equal(snap_onsets(rough, peaks, salience), [.59, 1.14, 1.73])
        self.assertIsNone(snap_onsets(rough, peaks[:2], salience[:2]))

    def test_failed_voice_conversion_keeps_original_and_reports_segment(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            time = np.arange(main.SR) / main.SR
            vocal = np.tile((.08 * np.sin(2 * np.pi * 300 * time))[:, None], (1, 2)).astype('float32')
            backing = vocal[::-1] * .25
            for name, audio in [('original', vocal + backing), ('vocals', vocal), ('instrumental', backing)]:
                sf.write(folder / (name + '.wav'), audio, main.SR, subtype='FLOAT')
            main.update(folder, mode='mix', state='ready', language='ko',
                        segments=[{'start': 0, 'end': 1, 'text': '원곡'}])
            with patch.object(main, 'GUIDE_MODELS', 'ready'), patch.object(main, 'SINGER_MODELS', 'ready'), \
                    patch.object(main, 'guided_vocals', return_value=vocal), \
                    patch.object(main, 'convert_sung_line') as convert:
                convert.return_value = (None, '음색 확인 실패')
                main.render_worker(folder, ['new lyrics'])
                self.assertEqual(main.state(folder)['converted_segments'], [])
                self.assertEqual(main.state(folder)['applied_lyrics'], ['원곡'])
                result, _ = sf.read(folder / 'result.wav')
                np.testing.assert_allclose(result, vocal + backing, atol=4e-5)
                convert.return_value = (-vocal, None)
                main.render_worker(folder, ['new lyrics'])
                self.assertEqual(main.state(folder)['converted_segments'], [1])

    def test_diction_shaping_does_not_layer_the_guide_pitch(self):
        from convert_singer import spectral_diction

        rate = main.SR
        time = np.arange(rate) / rate
        converted = (.14 * np.sin(2 * np.pi * 440 * time))[:, None].astype('float32')
        guide = (.14 * np.sin(2 * np.pi * 1460 * time))[:, None].astype('float32')
        shaped = spectral_diction(converted, guide, rate)
        self.assertEqual(shaped.shape, converted.shape)
        spectrum = np.abs(np.fft.rfft(shaped[:, 0] * np.hanning(rate)))
        self.assertEqual(np.argmax(spectrum), 440)
        self.assertLess(spectrum[1460], spectrum[440] * .01)

    def test_singer_handoff_uses_separate_references(self):
        from convert_singer import convert_turns

        rate = main.SR
        first = np.full((rate, 2), .15, dtype='float32')
        second = np.full((rate, 2), .35, dtype='float32')
        reference = np.concatenate((first, second))
        guide = reference * 0
        target_levels = []

        def convert(assets, guide_path, reference_path, output_path, length):
            local_reference, _ = sf.read(reference_path, dtype='float32')
            target_levels.append(float(local_reference.mean()))
            return np.full((length, 1), target_levels[-1], dtype='float32')

        with tempfile.TemporaryDirectory() as directory, patch('convert_singer.converted_take', side_effect=convert):
            audio = convert_turns(None, Path(directory), guide, reference, rate, [rate])
        self.assertEqual(audio.shape, (2 * rate, 1))
        np.testing.assert_allclose(target_levels, [.15, .35], atol=1e-6)
        np.testing.assert_allclose(audio[[rate // 2, 3 * rate // 2], 0], [.15, .35], atol=1e-6)
        self.assertAlmostEqual(float(audio[rate, 0]), .25, delta=.001)

    def test_vowel_smoothing_preserves_pitch_and_unvoiced_consonant(self):
        from vocal_cleanup import smooth_vowel_cycles

        rate = main.SR
        samples = np.arange(rate)
        wanted = .2 * np.sin(2 * np.pi * 250 * samples / rate)
        rough = .055 * np.sin(2 * np.pi * 375 * samples / rate)
        voice = (wanted + rough)[:, None].astype('float32')
        times = np.arange(201) * .005
        pitch = np.where(times < .65, 250., 0.)
        with patch('vocal_cleanup.fundamental', return_value=(pitch, times)):
            result = smooth_vowel_cycles(voice, voice, voice, rate)
        check = slice(rate // 5, rate * 3 // 5)
        spectrum = np.abs(np.fft.rfft(result[check, 0]))
        before = np.abs(np.fft.rfft(voice[check, 0]))
        self.assertGreater(spectrum[100], before[100] * .98)
        self.assertLess(spectrum[150], before[150] * .35)
        np.testing.assert_array_equal(result[int(rate * .75):], voice[int(rate * .75):])

    def test_sung_verifier_retries_the_same_audio_without_supplying_lyrics(self):
        from synthesis import sung_transcript
        from types import SimpleNamespace
        from unittest.mock import Mock

        verifier = Mock()
        verifier.feature_extractor.sampling_rate = 16000
        verifier.transcribe.side_effect = [
            ([SimpleNamespace(text="I want to do homework.")], None),
            ([SimpleNamespace(text="I don't want to do homework.")], None),
        ]
        with patch('faster_whisper.audio.decode_audio', return_value=np.full(4800, .08, dtype='float32')):
            heard = sung_transcript(verifier, 'actual.wav', 'en', "I don't want to do homework")
        self.assertEqual(heard, "I don't want to do homework.")
        retry = verifier.transcribe.call_args
        self.assertGreater(retry.args[0].size, 4800)
        self.assertNotIn('initial_prompt', retry.kwargs)
        self.assertNotIn('hotwords', retry.kwargs)

    def test_singer_failure_can_use_a_verified_recorded_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            vocal = np.full((main.SR, 2), .1, dtype='float32')
            for name, audio in [('original', vocal), ('vocals', vocal), ('instrumental', vocal * 0)]:
                sf.write(folder / (name + '.wav'), audio, main.SR, subtype='FLOAT')
            main.update(folder, mode='mix', state='ready', language='ko',
                        segments=[{'start': 0, 'end': 1, 'text': '원곡'}])

            def provide_recorded(*args, on_recorded, **kwargs):
                on_recorded(vocal * .8)
                return vocal * .6

            with patch.object(main, 'GUIDE_MODELS', 'ready'), patch.object(main, 'SINGER_MODELS', 'ready'), \
                    patch.object(main, 'guided_vocals', side_effect=provide_recorded), \
                    patch.object(main, 'convert_sung_line', return_value=(None, '가사 검사 실패')), \
                    patch.object(main, 'recover_recorded_vocal', return_value=-vocal) as recover:
                main.render_worker(folder, ['new lyrics'])
            recover.assert_called_once()
            self.assertEqual(main.state(folder)['applied_lyrics'], ['new lyrics'])
            self.assertEqual(main.state(folder)['recorded_fallback_segments'], [1])
            self.assertEqual(main.state(folder)['converted_segments'], [])

    def test_recovers_stem_gain_only_when_the_stems_recombine(self):
        rate = main.SR
        time = np.arange(rate) / rate
        vocal = np.column_stack((.21 * np.sin(2 * np.pi * 270 * time),
                                 .18 * np.sin(2 * np.pi * 270 * time))).astype('float32')
        backing = np.column_stack((.29 * np.sin(2 * np.pi * 153 * time),
                                   .30 * np.sin(2 * np.pi * 153 * time))).astype('float32')
        v, b = main.restore_stem_levels(vocal + backing, vocal * .7, backing * .8)
        np.testing.assert_allclose(v, vocal, atol=1e-6)
        np.testing.assert_allclose(b, backing, atol=1e-6)
        other = np.roll(vocal, 10, axis=0)
        v, b = main.restore_stem_levels(other + backing, vocal, backing)
        np.testing.assert_array_equal(v, vocal)
        np.testing.assert_array_equal(b, backing)

    def test_vowel_median_discards_isolated_clicks_without_touching_consonants(self):
        from vocal_cleanup import restore_vowels

        rate = main.SR
        time = np.arange(rate) / rate
        clean = (.15 * np.sin(2 * np.pi * 245 * time))[:, None].astype('float32')
        audio = clean.copy()
        point = int(rate * .32)
        audio[point:point + 9, 0] += .3
        ticks = np.arange(201) * .005
        pitch = np.where(ticks < .65, 245., 0.)
        with patch('vocal_cleanup.fundamental', return_value=(pitch, ticks)):
            result = restore_vowels(audio, clean, clean, rate)
        self.assertLess(np.max(np.abs(result[point:point + 9] - clean[point:point + 9])), .08)
        np.testing.assert_array_equal(result[int(rate * .75):], audio[int(rate * .75):])

    def test_consonant_guard_cuts_excess_without_dulling_a_matching_consonant(self):
        from vocal_cleanup import tame_consonant_noise

        rate = main.SR
        time = np.arange(rate) / rate
        low = .18 * np.sin(2 * np.pi * 440 * time)
        treble = .10 * np.sin(2 * np.pi * 8200 * time)
        generated = (low + treble)[:, None].astype('float32')
        guide = (low + (time >= .5) * treble)[:, None].astype('float32')
        result = tame_consonant_noise(generated, guide, rate)
        first = slice(rate // 8, 3 * rate // 8)
        last = slice(5 * rate // 8, 7 * rate // 8)
        self.assertLess(np.linalg.norm(result[first, 0] - low[first]),
                        .35 * np.linalg.norm(treble[first]))
        np.testing.assert_allclose(result[last], generated[last], atol=1e-6)

    def test_rebuilt_vocal_keeps_verified_take_if_a_word_is_lost_in_the_mix(self):
        from unittest.mock import Mock

        reference = np.full((main.SR, 2), .2, dtype='float32')
        verified = reference * .9
        rebuilt = reference * .7
        singer = Mock()
        singer.improves.return_value = True
        checks = [(slice(None), singer, [])]
        with tempfile.TemporaryDirectory() as directory, \
                patch('harmonic_vocal.rebuild_clean_vocal', return_value=rebuilt), \
                patch.object(main, 'score_vocals', return_value=1.), \
                patch.object(main, 'exported_line_matches', return_value=False):
            result = main.verify_rebuilt_vocal(reference, reference, verified, checks, reference,
                                               reference * 0, .2, Path(directory),
                                               'keep all words', 'old line', 'en', Mock())
        self.assertIs(result, verified)

    def test_phrase_dynamics_softens_a_vowel_peak_and_preserves_unvoiced_samples(self):
        from harmonic_vocal import match_phrase_dynamics

        rate = main.SR
        times = np.arange(rate) / rate
        reference = (.15 * np.sin(2 * np.pi * 240 * times))[:, None].astype('float32')
        vocal = reference.copy()
        burst = slice(round(.31 * rate), round(.35 * rate))
        vocal[burst] *= 2.
        ticks = np.arange(201) * .005
        notes = np.where(ticks < .60, 240., 0.)
        with patch('harmonic_vocal.fundamental', return_value=(notes, ticks)):
            shaped = match_phrase_dynamics(vocal, reference, reference, rate)
        self.assertLess(np.linalg.norm(shaped[burst]), .90 * np.linalg.norm(vocal[burst]))
        np.testing.assert_allclose(shaped[round(.8 * rate):], vocal[round(.8 * rate):], atol=1e-7)

    def test_vowel_resonance_recovery_leaves_sibilance_and_unvoiced_audio_alone(self):
        from harmonic_vocal import restore_vowel_projection

        rate = main.SR
        time = np.arange(rate) / rate
        body = .2 * np.sin(2 * np.pi * 500 * time)
        presence = .01 * np.sin(2 * np.pi * 2500 * time)
        sibilance = .014 * np.sin(2 * np.pi * 8500 * time)
        vocal = (body + presence + sibilance)[:, None].astype('float32')
        reference = (body + 3.5 * presence + sibilance)[:, None].astype('float32')
        ticks = np.arange(201) * .005
        notes = np.where(ticks < .70, 250., 0.)
        with patch('harmonic_vocal.fundamental', return_value=(notes, ticks)):
            result = restore_vowel_projection(vocal, vocal, reference, rate)

        region = slice(rate // 5, 3 * rate // 5)
        original = abs(np.fft.rfft(vocal[region, 0]))
        edited = abs(np.fft.rfft(result[region, 0]))
        lower, mid, high = 200, 1000, 3400
        unvoiced = slice(4 * rate // 5, None)
        level = np.linalg.norm(result[unvoiced]) / np.linalg.norm(vocal[unvoiced])
        self.assertGreater(edited[mid] / edited[lower], 1.2 * original[mid] / original[lower])
        self.assertAlmostEqual(edited[high] / (original[high] * level), 1., delta=.005)
        np.testing.assert_allclose(result[unvoiced], vocal[unvoiced] * level, atol=1e-6)

    def test_louder_second_edit_keeps_the_first_edit_and_unmodified_audio_at_source_level(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            vocal = np.full((3 * main.SR, 2), .1, dtype='float32')
            backing = np.full_like(vocal, .25)
            for name, audio in [('original', vocal + backing), ('vocals', vocal), ('instrumental', backing)]:
                sf.write(folder / (name + '.wav'), audio, main.SR, subtype='FLOAT')
            segments = [{'start': i, 'end': i + 1, 'text': '원곡'} for i in range(3)]
            main.update(folder, mode='mix', state='ready', language='ko', segments=segments)
            phrase = vocal[:main.SR]
            with patch.object(main, 'SINGER_MODELS', 'ready'), patch.object(main, 'GUIDE_MODELS', 'ready'), \
                    patch.object(main, 'guided_vocals', return_value=phrase), \
                    patch.object(main, 'convert_sung_line', side_effect=[(phrase * 2, None), (phrase * 20, None)]):
                main.render_worker(folder, ['first', 'second', '원곡'])
            self.assertEqual(main.state(folder)['applied_lyrics'], ['first', 'second', '원곡'])
            self.assertEqual(main.state(folder)['converted_segments'], [1, 2])
            result, _ = sf.read(folder / 'result.wav')
            np.testing.assert_allclose(result[main.SR // 2], .45, atol=4e-5)
            self.assertLess(abs(result).max(), 1.)
            np.testing.assert_allclose(result[2 * main.SR:], .35, atol=4e-5)

    def test_recorded_vowels_preserve_stereo_length_and_skip_unrelated_notes(self):
        try:
            import pyworld
        except ImportError:
            self.skipTest("optional vocal guide dependencies")
        from korean_guide import RATE, f0_track
        from singer import singer_vowels

        # Cross a block boundary and finish on a partial analysis frame.
        t = np.arange(6 * RATE + 5003) / RATE
        phase = 2 * np.pi * 220 * t
        reference = np.column_stack([.12 * np.sin(phase + shift) + .07 * np.sin(2 * phase + shift)
                                     for shift in (0, .25)])
        pitch = f0_track(np.ascontiguousarray(reference.mean(axis=1)), pyworld)
        guide = .07 * np.sin(phase) + .09 * np.sin(3 * phase)
        rendered = singer_vowels(guide, reference, pitch, pyworld)
        self.assertEqual(rendered.shape, reference.shape)
        self.assertTrue(np.all(np.isfinite(rendered)))
        self.assertGreater(np.max(abs(rendered[:, 0] - rendered[:, 1])), .001)
        self.assertIsNone(singer_vowels(guide, reference, pitch * 2, pyworld))

    def test_consonants_stay_short_between_fixed_word_anchors(self):
        seconds = np.linspace(0, .4, 81)
        voiced = ((seconds > .05) & (seconds < .17)) | ((seconds > .24) & (seconds < .36))
        source = np.array([0., .2, .4])
        target = np.array([0., .7, 1.4])
        uniform = seconds * (1.4 / .4)
        adjusted = articulate_timing(seconds, voiced, source, target, uniform)
        np.testing.assert_allclose(adjusted[[0, 40, 80]], target)
        self.assertTrue(np.all(np.diff(adjusted) > 0))
        self.assertLess(adjusted[5], uniform[5] * .65)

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

            def fake_editor(editor, reference, work, text, language, *, source, window, retry, compact):
                attempts.append((text, window, retry))
                samples, rate = sf.read(source or reference)
                output = work / 'edit0.wav'
                sf.write(output, samples * .8, rate, subtype='FLOAT')
                return output

            with patch.object(main, 'find_editor', return_value=('test', 'models')), \
                 patch.object(main, 'recognize_candidate', return_value=segments[0]['text']) as verify, \
                 patch.object(main, 'edit_vocals', side_effect=fake_editor):
                main.render_worker(d, requested)
                self.assertEqual(len(attempts), 2)
                self.assertIn(segments[1]['text'], attempts[-1][0])
                self.assertEqual(main.state(d)['failed_segments'], [1])
                self.assertEqual(main.state(d)['applied_lyrics'][0], segments[0]['text'])
                got, _ = sf.read(d / 'result.wav')
                np.testing.assert_allclose(got, original, atol=4e-5)

                verify.return_value = requested[0]
                main.render_worker(d, requested)
                self.assertEqual(main.state(d)['failed_segments'], [])
                self.assertEqual(main.state(d)['applied_lyrics'], requested)
                got, _ = sf.read(d / 'result.wav')
                np.testing.assert_allclose(got[:main.SR // 2], original[:main.SR // 2], atol=4e-5)

    def test_native_failure_keeps_log_and_retries_with_smaller_vae_tiles(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as directory:
            d = Path(directory)
            backend = d / 'ace-synth-test'
            backend.write_text("#!/usr/bin/env bash\nprintf 'model allocation failed\\n' >&2\n"
                               "if [[ \"$*\" == *'--vae-chunk 256'* ]]; then exit 8; fi\n"
                               "kill -9 $$\n")
            backend.chmod(0o700)
            time = np.arange(main.SR) / main.SR
            vocal = (.10 * np.sin(2 * np.pi * 440 * time))[:, None].repeat(2, axis=1)
            sf.write(d / 'vocals.wav', vocal, main.SR, subtype='FLOAT')
            sf.write(d / 'instrumental.wav', np.zeros_like(vocal), main.SR, subtype='FLOAT')
            lines = [{'start': 0, 'end': 1, 'text': '아침'}]
            main.update(d, state='ready', mode='split', segments=lines, language='ko')
            with patch.object(main, 'find_editor', return_value=(backend, d)):
                main.render_worker(d, ['저녁'])

            result = main.state(d)
            self.assertEqual(result['failed_segments'], [1])
            self.assertIn('코드 8', result['message'])
            self.assertIn('model allocation failed', (d / 'synthesis-error.log').read_text())
            stored, _ = sf.read(d / 'result.wav')
            np.testing.assert_allclose(stored, vocal, atol=4e-5)

if __name__=='__main__':unittest.main()
