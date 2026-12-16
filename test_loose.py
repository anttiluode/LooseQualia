"""python3.13 -m unittest -v test_loose. Tiny random models: checks the wiring, not the pictures."""
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

import loose
import painter
import tiny


class LooseQualia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.app = loose.Loose(tiny.lens(), size=128, per_leg=3, limit=200, runs=cls.dir.name)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_spot_is_what_the_painter_reads_first(self):
        app = self.app
        raw = app.exp.sp.raw(app.exp.body.p)
        embeds, s, e = painter.spot_embeds(app.lens, app.lm, raw)
        first = embeds[e - 1, :16].float().numpy()        # the first of the three states FLUX reads
        self.assertTrue(np.allclose(first, raw, rtol=1e-2, atol=1e-2))
        other = painter.spot_embeds(app.lens, app.lm, -raw)[0]
        self.assertFalse(np.allclose(embeds[e - 1].float().numpy(), other[e - 1].float().numpy()))
        self.assertTrue(np.allclose(embeds[e:].float().numpy(), other[e:].float().numpy()))        # sealed

    def test_words_knob(self):
        app = self.app
        embeds, s, e = painter.spot_embeds(app.lens, app.lm, app.exp.sp.raw(app.exp.body.p))
        self.assertIs(painter.knob_words(app.lens, embeds, s, e, 1.0)[0], embeds)
        turned = painter.knob_words(app.lens, embeds, s, e, 0.0)[0]
        self.assertFalse(np.allclose(turned[s:e].float().numpy(), embeds[s:e].float().numpy()))

    def test_legs_paint_every_source_and_save_a_film(self):
        app = self.app
        for source, words, picture, mind in (('spot', 1.0, 1.0, 1.0), ('spot', 2.0, 1.5, 1.5), ('word', 1.0, 1.0, 1.0),
                                             ('thought', 1.0, 1.0, 1.0)):
            app.set_knob(dict(source=source, words=words, picture=picture, mind=mind, per_step=2))
            app.exp.thought = 'a quiet harbour'
            app.exp.queue.append(dict(op='go', a=app.exp.sp.words[7 + app.count % 5]))
            before = app.count
            app.leg()
            self.assertGreater(app.count, before, source)
        got = app.new_frames(-1)
        self.assertTrue(got['items'][0]['img'].startswith('data:image/jpeg'))
        app.set_knob(dict(source='spot', per_step=1, words=1.0, picture=1.0, mind=1.0))
        app.leg()                                       # a decision of its own, not one we queued
        self.assertTrue(app.film()['ok'])
        self.assertTrue(app.state()['trail'])

    def test_fence_and_filter(self):
        app = self.app
        self.assertTrue(app.fence.blocked('two corpses'))
        self.assertFalse(app.fence.blocked('a skillful sextant'))
        self.assertIsNone(app.exp.sp.vec('murder'))
        self.assertFalse(any(app.fence.blocked(w) for w in app.exp.sp.words))
        app.filter = painter.PictureFilter(classify=lambda img: [dict(label='nsfw', score=0.9)])
        before = app.count
        app.set_knob(dict(source='spot'))
        app.exp.queue.append(dict(op='go', a=app.exp.sp.words[11]))
        app.leg()
        app.filter = None
        self.assertEqual(app.count, before)
        self.assertGreater(app.skipped, 0)

    def test_it_does_not_stay_stuck(self):
        app = self.app
        app.exp.steer, app.heard_at, app.been = 1.0, None, []
        before = app.exp.stats["listens"]
        self.assertTrue(loose.broken('anime and anime,, and,,,,,,,,,,,,,,'))
        self.assertFalse(loose.broken('I am thinking about the sea and the ships that cross it.'))
        app.exp.listen()
        app.exp.listen()                                     # same spot, same push: asked only once
        self.assertEqual(app.exp.stats['listens'] - before, 1)
        app.exp.steer = 2.0
        app.exp.listen()
        self.assertEqual(app.exp.stats['listens'] - before, 2)
        self.assertEqual([app.circling() for _ in range(4)], [False, False, False, True])
        start = app.exp.body.p.copy()
        app.carry_away()
        self.assertGreater(float(np.linalg.norm(app.exp.body.p - start)), 0.5 * app.exp.sp.m)
        self.assertTrue(any('restless:' in e['text'] for e in app.exp.events))

    def test_stop_drops_what_the_audience_has_not_seen(self):
        app = self.app
        guard = app.set_guard(dict(freeze=True, black=True))['guard']
        self.assertEqual(guard['drop'], app.count - 1)
        self.assertEqual(guard['stops'], 1)                  # the voice is told to forget what it had queued
        app.exp.thought = 'I will look at the sea.'
        self.assertEqual(app.new_frames(-1)['say'], 'I will look at the sea.')
        app.exp.thought = 'blood everywhere'                 # a fenced thought is never read out
        self.assertEqual(app.new_frames(-1)['say'], '')
        self.assertEqual(app.new_frames(-1)['items'], [])
        self.assertEqual(app.set_guard(dict(freeze=False, black=False))['guard']['drop'], app.count - 1)

    def test_server(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), loose.handler(self.app))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{srv.server_address[1]}'
        try:
            for path in ('/', '/picture.js', '/preview', '/layout', '/state', '/frames?after=-1'):
                self.assertEqual(urllib.request.urlopen(base + path).status, 200, path)
            post = lambda headers: urllib.request.urlopen(urllib.request.Request(
                base + '/knob', data=json.dumps(dict(words=9)).encode(), headers=headers))
            self.assertEqual(json.load(post({'Content-Type': 'application/json'}))['knob']['words'], 3.0)
            with self.assertRaises(urllib.error.HTTPError):
                post({'Content-Type': 'text/plain'})
            self.app.set_knob(dict(words=1.0))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == '__main__':
    unittest.main()
