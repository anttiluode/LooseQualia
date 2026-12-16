"""LooseQualia: a frozen Qwen walks through its own concepts and FLUX paints where it stands.

    python3.13 loose.py              then open http://127.0.0.1:8020
    python3.13 loose.py --tiny       random tiny models, to check the plumbing without downloads

One Qwen (the 4B text encoder of FLUX.2 klein) is the landscape, the explorer's mind and the reader for the
painter. It walks a leg, then the card is handed to FLUX, which paints every step of that leg.
"""
import argparse
import base64
import io
import json
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

import painter
import qwen
from explorer import Expedition, GOALS
from img_knob import contrast_1d, write_animation
from space import Space, unit

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ('spot', 'word', 'thought')


def fenced_words(fence, out_dir):
    with open(os.path.join(HERE, 'data', 'words.json'), encoding='utf-8') as f:
        data = json.load(f)
    keep = [i for i, w in enumerate(data['w']) if not fence.blocked(w)]
    for key in ('w', 'lexi', 'kind'):
        data[key] = [data[key][i] for i in keep]
    data['p'] = np.asarray(data['p']).reshape(-1, 3)[keep].ravel().tolist()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'words_fenced.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return path


def broken(text):
    """Words that fell apart under too strong a push: one sign or word over and over."""
    words = re.findall(r'\w+', text.lower())
    return bool(re.search(r'([^\w\s])\1{5,}', text)) or (len(words) >= 8 and len(set(words)) / len(words) < 0.4)


class Loose:
    def __init__(self, lens, picture_filter=None, fence=None, size=512, seed=42, per_leg=7, limit=None,
                 goal=GOALS[0], start='thought', runs=os.path.join(HERE, 'runs')):
        self.lens, self.filter, self.fence = lens, picture_filter, fence or painter.Fence()
        self.lm = qwen.Lm(lens.encoder, lens.pipe.tokenizer, lens.device)
        self.lm.read = lens.out_layers[0] - 1          # the block whose output FLUX reads first
        lens.swap.use(lens.encoder)
        print('reading the words (cached after the first run)...', flush=True)
        space = Space(self.lm, words_file=fenced_words(self.fence, runs), limit=limit, cache_dir=runs)
        painter.pca_layout(space)
        clean = space.clean
        space.clean = lambda c: '' if self.fence.blocked(c) else clean(c)
        self.exp = Expedition(self.lm, space, goal=goal, start=start, step_delay=0.0)
        self.knob = dict(source='spot', words=1.0, picture=1.0, mind=1.0, sealed=True, per_step=1, restless=True)
        self.size, self.seed, self.per_leg = size, seed, per_leg
        self.folder = os.path.join(runs, time.strftime('%Y%m%d-%H%M%S'))
        os.makedirs(self.folder, exist_ok=True)
        self.lock = threading.Lock()
        self.frames, self.count, self.skipped = [], 0, 0
        self.guard = dict(freeze=False, black=False, drop=-1, stops=0)    # drop: nothing up to this frame may be shown
        self.cursor = None              # (spot being painted, steps of the leg still ahead of it)
        self.last_spot, self.walked = None, []
        self.been, self.heard_at = [], None     # for getting unstuck
        self.rng = np.random.default_rng(seed)
        self._watch()

    # ------------------------------------------------------------------ listening in on the explorer
    def _watch(self):
        observe, reply = self.exp.observe, self.lm.reply

        def seen(first=False):
            observe(first)
            self.walked.append(dict(p=self.exp.body.p.copy(), word=self.exp.near[0][0]))

        def thinking(user, max_new_tokens=70, temperature=0.7, add=None, seed=None):
            beta, hook = self.knob['mind'], None
            if beta != 1.0 and add is None and temperature > 0:     # the knob on its own reading, not on LISTEN
                def turn(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] < 2:                              # only the pass that reads the prompt
                        return None
                    h = h.clone()
                    h[0] = contrast_1d(h[0].float(), beta).to(h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hook = self.lm.layers[self.lm.read].register_forward_hook(turn)
            try:
                return reply(user, max_new_tokens=max_new_tokens, temperature=temperature, add=add, seed=seed)
            finally:
                if hook:
                    hook.remove()

        listen = self.exp.listen

        def listen_once():
            exp = self.exp
            spot, strength = exp.body.p.copy(), exp.steer
            if self.heard_at is not None and self.heard_at[1] == strength \
                    and np.linalg.norm(spot - self.heard_at[0]) < 0.25 * exp.sp.m:
                exp.recent.append('You already listened here. It says the same thing until you move.')
                exp.event('(already listened at this spot, not asking again)', 'world')
                return
            self.heard_at = (spot, strength)
            listen()
            if broken(exp.listens[-1]['here']):             # do not feed the breakage back into its mind
                exp.recent[-1] = 'You listened here, but only broken words came out.'
                exp.event(f'(the words broke at listen strength {strength:g}; around 1 is safer)', 'world')

        self.exp.observe, self.lm.reply, self.exp.listen = seen, thinking, listen_once
        self.walked.append(dict(p=self.exp.body.p.copy(), word=self.exp.near[0][0]))

    # ------------------------------------------------------------------ getting unstuck
    def circling(self):
        """True when the nearest concepts are still largely those of three decisions ago."""
        self.been = (self.been + [{w for w, _, _ in self.exp.near}])[-4:]
        return len(self.been) == 4 and len(self.been[0] & self.been[-1]) >= 3

    def carry_away(self):
        """The program, not the model, picks a far word and sends the explorer there. The page says so."""
        exp, sp = self.exp, self.exp.sp
        cos = sp.U @ unit(exp.body.p)
        common = min(len(sp.words), 3000)                   # the list starts with the common words
        far = np.argsort(cos[:common])[:max(common // 5, 1)]
        here, there = exp.near[0][0], sp.words[int(self.rng.choice(far))]
        exp.event(f'restless: it was circling "{here}", so the program sends it to "{there}"', 'you')
        exp.recent = [f'You had been circling "{here}" for too long and are being carried away.']
        exp.last_actions, self.been = [], []
        exp.act({'op': 'go', 'a': there}, by='restless')

    # ------------------------------------------------------------------ one leg: walk, then paint
    def shots(self, walked, k):
        """What to paint for this leg: (caption, spot or None, prompt or None, steps still ahead)."""
        if k['source'] == 'thought':
            return [(self.exp.thought, None, self.exp.thought, 0)] if self.exp.thought.strip() else []
        if not walked:
            return []
        n = len(walked)
        picks = sorted({round(i) for i in np.linspace(0, n - 1, min(n, self.per_leg))})
        out = []
        for i in picks:
            w = walked[i]
            if k['source'] == 'word':
                out.append((w['word'], w['p'], f"{painter.CARRIER} {w['word']}", n - 1 - i))
                continue
            prev = self.last_spot if self.last_spot is not None else w['p']
            for j in range(1, k['per_step'] + 1):          # spots between two steps make a smoother film
                out.append((f"near {w['word']}", prev + (w['p'] - prev) * j / k['per_step'], None, n - 1 - i))
            self.last_spot = w['p']
        return out

    def paint(self, walked):
        k = dict(self.knob)
        ready = []
        for caption, spot, prompt, ahead in self.shots(walked, k):
            if self.fence.blocked(caption):
                self.skipped += 1
                continue
            if prompt is None:
                embeds, s, e = painter.spot_embeds(self.lens, self.lm, self.exp.sp.raw(spot), sealed=k['sealed'])
                cond = painter.knob_words(self.lens, embeds, s, e, k['words'])
            else:
                cond = self.lens.condition(prompt, k['words'], 0, k['sealed'], False, False, '', 0.0, 0, 7919, turn=True)
            ready.append((caption, spot, ahead, tuple(t.cpu() for t in cond)))
        for caption, spot, ahead, cond in ready:            # the card changes hands once per leg
            began = time.time()
            img, _ = self.lens.generate(caption, target='text' if k['picture'] == 1.0 else 'spatial',
                                        beta=k['picture'], stage='double', size=self.size, seed=self.seed,
                                        steps=4, prepared=cond)
            self.cursor = None if spot is None else (spot, ahead)
            if self.filter and not self.filter.ok(img):
                self.skipped += 1
                self.exp.event('(a picture was held back by the filter)', 'world')
                continue
            self.keep(img, caption, k, round(time.time() - began, 1))
            if self.exp.paused:
                break
        self.cursor = None

    def keep(self, img, caption, knob, seconds):
        img.save(os.path.join(self.folder, f'frame_{self.count:05d}.png'))
        with open(os.path.join(self.folder, 'log.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(frame=self.count, caption=caption, **knob)) + '\n')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=90)
        data = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        with self.lock:
            self.frames = (self.frames + [dict(i=self.count, img=data, caption=caption, seconds=seconds)])[-60:]
            self.count += 1

    def leg(self):
        self.lens.swap.use(self.lens.encoder)
        self.walked = self.walked[-1:] if self.count == 0 else []
        if self.knob['restless'] and not self.exp.queue and self.circling():
            self.carry_away()
        else:
            self.exp.think()
        self.paint(self.walked)

    def run(self, stop):
        while not stop.is_set():
            if self.exp.paused and not self.exp.queue:
                time.sleep(0.2)
                continue
            try:
                self.leg()
            except Exception as e:          # keep the page alive; show the error in the log
                import traceback
                traceback.print_exc()
                self.exp.event(f'(error: {e!r})', 'world')
                time.sleep(2.0)

    # ------------------------------------------------------------------ for the page
    def state(self):
        s = self.exp.state()
        cursor = self.cursor
        if cursor:                          # keep the galaxy where the newest picture was painted
            spot, ahead = cursor
            s['pos'] = self.exp.sp.to3d(spot).tolist()
            if ahead:
                s['trail'] = s['trail'][:-ahead] or s['trail'][:1]
        return s

    def new_frames(self, after):
        with self.lock:
            after = max(after, self.guard['drop'])              # dropped pictures are not even sent
            return dict(items=[f for f in self.frames if f['i'] > after][:6], count=self.count,
                        skipped=self.skipped, guard=dict(self.guard), folder=self.folder,
                        say='' if self.fence.blocked(self.exp.thought) else self.exp.thought)

    def set_guard(self, c):
        """Freeze / black / drop, from the preview window or the show window. It lives here so both obey it."""
        with self.lock:
            for name in ('freeze', 'black'):
                if name in c:
                    self.guard[name] = bool(c[name])
            if c.get('drop') or c.get('freeze'):
                self.guard['drop'] = self.count - 1
            if c.get('drop') or c.get('freeze') or c.get('black'):
                self.guard['stops'] += 1                        # tells the voice to forget what it was about to say
            return dict(ok=True, guard=dict(self.guard))

    def set_knob(self, c):
        k = self.knob
        if c.get('source') in SOURCES:
            k['source'] = c['source']
        for name, lo, hi in (('words', 0.0, 3.0), ('picture', 0.0, 2.5), ('mind', 0.3, 2.0)):
            if name in c:
                k[name] = float(np.clip(float(c[name]), lo, hi))
        for name in ('sealed', 'restless'):
            if name in c:
                k[name] = bool(c[name])
        if 'per_step' in c:
            k['per_step'] = int(np.clip(int(c['per_step']), 1, 6))
        return dict(ok=True, knob=k)

    def film(self, fps=8):
        names = sorted(n for n in os.listdir(self.folder) if n.startswith('frame_'))[-600:]
        if len(names) < 2:
            return dict(ok=False, error='not enough frames yet')
        images = [Image.open(os.path.join(self.folder, n)).convert('RGB') for n in names]
        paths = write_animation(self.folder, images, fps=fps, loop=False)
        return dict(ok=True, files=[os.path.basename(p) for p in paths], folder=self.folder)


def handler(app):
    html = 'text/html; charset=utf-8'
    pages = {'/': ('index.html', html), '/picture.js': ('picture.js', 'text/javascript'),
             '/preview': ('preview.html', html)}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype='application/json', code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj):
            self.send(json.dumps(obj).encode())

        def local(self):
            return self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')

        def do_GET(self):
            url = urlparse(self.path)
            if not self.local():
                return self.send(b'no', 'text/plain', 403)
            if url.path == '/layout':
                self.json(app.exp.layout())
            elif url.path == '/state':
                self.json(app.state())
            elif url.path == '/frames':
                self.json(app.new_frames(int(parse_qs(url.query).get('after', ['-1'])[0])))
            elif url.path in pages:
                name, ctype = pages[url.path]
                with open(os.path.join(HERE, 'static', name), 'rb') as f:
                    self.send(f.read(), ctype)
            else:
                self.send(b'', 'text/plain', 404)

        def do_POST(self):
            if not self.local() or self.headers.get('Content-Type') != 'application/json':
                return self.send(b'no', 'text/plain', 403)
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            path = urlparse(self.path).path
            if path == '/cmd':
                self.json(app.exp.command(body))
            elif path == '/knob':
                self.json(app.set_knob(body))
            elif path == '/guard':
                self.json(app.set_guard(body))
            elif path == '/film':
                self.json(app.film())
            else:
                self.send(b'', 'text/plain', 404)
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=int, default=512, help='picture size; bigger is slower')
    ap.add_argument('--seed', type=int, default=42, help='noise seed, the same for every frame')
    ap.add_argument('--per-leg', type=int, default=7, help='most steps painted after one decision')
    ap.add_argument('--goal', default=GOALS[0])
    ap.add_argument('--start', default='thought', help='the word the explorer wakes up at')
    ap.add_argument('--limit', type=int, help='use only the first N words')
    ap.add_argument('--no-filter', action='store_true', help='show pictures without the classifier')
    ap.add_argument('--port', type=int, default=8020)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--tiny', action='store_true', help='random tiny models, plumbing only')
    a = ap.parse_args(argv)
    picture_filter = None
    if a.tiny:
        import tiny
        lens, a.size, a.limit = tiny.lens(), 128, a.limit or 300
    else:
        import faulthandler
        from flux_knob import KleinLens
        faulthandler.enable()
        if not a.no_filter:
            try:
                picture_filter = painter.PictureFilter()
            except Exception as e:      # asked for a filter and cannot have one: do not run without saying so
                raise SystemExit(f'The picture filter could not load ({e}). Fix that, or run with --no-filter.')
        lens = KleinLens()
    app = Loose(lens, picture_filter, size=a.size, seed=a.seed, per_leg=a.per_leg, limit=a.limit, goal=a.goal,
                start=a.start)
    if not a.tiny:          # if this is gibberish, the explorer's mind is not working
        print('The mind, asked to say hello:', app.lm.reply('Say hello in one short sentence.', 30, 0), flush=True)
    stop = threading.Event()
    threading.Thread(target=app.run, args=(stop,), daemon=True).start()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), handler(app))
    url = f'http://127.0.0.1:{a.port}'
    print(f'LooseQualia is running at {url}  (Ctrl+C to stop)', flush=True)
    print(f'For a live show, keep {url}/preview open where the audience cannot see it.', flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop.set()


if __name__ == '__main__':
    main()
