# LooseQualia

> **The latest version is [LooseQualia3](https://github.com/anttiluode/LooseQualia3)**, where the explorer moves
> more: its walking wears the model, and the wear fades again.

A frozen Qwen walks through its own concepts. FLUX paints where it stands. A contrast knob sits in between.

It joins two earlier projects: [InnerSpace](https://github.com/anttiluode/InnerSpace) (the explorer and its
galaxy) and [SemanticControlKnob](https://github.com/anttiluode/SemanticControlKnob) (the knob on
FLUX.2 klein).

**Status:** it runs on the real weights on an RTX 3060 (12 GB). The automated tests use tiny random models.

## Run it

Python 3.10 or newer, an NVIDIA card (written for 12 GB).

```
git clone https://github.com/anttiluode/LooseQualia
cd LooseQualia
python -m pip install -r requirements.txt
python loose.py
```

On Windows, install the CUDA build of torch first if you do not have it (pick the command at
[pytorch.org](https://pytorch.org/get-started/locally/)).

It opens http://127.0.0.1:8020. The first run downloads FLUX.2 klein 4B (about 16 GB, reused if you already
have it) and a small picture filter, then reads 8,000 words through the model once. It also prints one line,
`The mind, asked to say hello: ...`. If that line is gibberish, the explorer's mind is not working.

## How the pieces connect

One model does three jobs. The Qwen3 4B that FLUX.2 klein uses as its text encoder is also the landscape the
explorer walks in and the mind that decides where to go.

- The explorer stands at a vector in the state after block 8 (counting from 0).
- FLUX reads that same Qwen at hidden states 9, 18 and 27. State 9 is the output of block 8.
- So the spot is written directly into the carrier prompt `a photograph of <spot>`, in the last word's place.
  The later layers process it and FLUX paints the result. No word is chosen for it.

The two do not fit in 12 GB together, so they take turns: the explorer makes one decision and walks a leg,
then the card goes to FLUX, which paints the steps of that leg.

The galaxy positions are a PCA of this model's own word states.

## The controls

| control | what it does |
| --- | --- |
| paint: the spot itself | the vector where the explorer stands |
| paint: the nearest word | `a photograph of <word>`, for comparison |
| paint: what it thinks | the explorer's last sentence as the prompt |
| sealed | the slots after the words are replaced with those of an empty prompt, so only the words carry the meaning |
| in-betweens | extra pictures between two steps |
| knob: words | contrast on what FLUX reads. 1 changes nothing, 0 leaves one direction |
| knob: picture | the same contrast inside FLUX's double-stream blocks |
| knob: its mind | the same contrast on the prompt the explorer reads before it decides |
| show after | seconds a picture waits before it appears |
| Freeze, Black, Size, Save film | Esc is Freeze and Black together |

The noise seed is the same for every picture, so changes come from where the explorer is.

## The page

Four columns, so no window sits on another: stats and journal, the galaxy with its goal, Listen and log, the
painting, and the explorer's mind with the controls. **Size** cycles the picture: normal, bigger (knobs put
away), full screen. A window narrower than 1200 px stacks them and scrolls.

**Read its thoughts aloud** uses the browser's own speech voices; pick one under the checkbox. A thought is
spoken after the same delay as a picture. If the explorer thinks faster than the voice talks, older thoughts
are skipped. STOP, Freeze and Black silence it, and fenced words are never read. Some voices (the "Online"
ones in Edge) send the text to the browser maker's server to be spoken.

## When it gets stuck

A small model likes to circle one idea, or to choose LISTEN again and again on one spot. Three things act
against that:

- **restless** (on by default): if its nearest concepts are still largely the same as three decisions ago, the
  program picks a far word and sends it there. That move is the program's, not the model's, and the log says so.
- The same spot at the same listen strength is only listened to once.
- If the listening words fall apart (usually strength 2 to 3), they are not fed back into its thinking.

## Showing it live

Open http://127.0.0.1:8020/preview in a second window that the audience cannot see. Pictures appear there as
soon as they are painted, and in the main window after the delay. **STOP** (Esc) blacks out the show and
drops what is waiting.

There are two other guards, and both are limited:

- `fence.txt` is a list of blocked words. It is applied to the word list, the explorer's thoughts and the
  captions. It cannot stop a picture whose words are all harmless.
- A classifier checks each picture for **sexual content only**. It does not look for violence or anything
  else, and it can miss things.

Every picture that passed the classifier is saved in `runs/<time>/`, including ones you stopped from being
shown. "Save film" uses those files, so look through them before sharing a film.

## Options

`--size 768` (bigger is slower), `--seed`, `--per-leg`, `--goal`, `--start`, `--port`, `--no-browser`,
`--no-filter` (without it the program refuses to start if the filter cannot load).

`--tiny` runs random tiny models, to check the plumbing without any download. `python -m unittest test_loose`
runs the tests the same way.

## Files

`loose.py` the program, `painter.py` spot to picture, `static/` the pages, `tiny.py` the test models.
`space.py`, `ring.py`, `explorer.py`, `brain.py`, `qwen.py` and `data/words.json` come unchanged from
InnerSpace (its page is rearranged here). `flux_knob.py` and `img_knob.py` come unchanged from SemanticControlKnob.

MIT licence. FLUX.2 klein 4B and Qwen3 are Apache 2.0.
