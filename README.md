# LooseQualia

A frozen Qwen walks through its own concepts. FLUX paints where it stands. A contrast knob sits in between.

It joins two earlier projects: [InnerSpace](https://github.com/anttiluode/InnerSpace) (the explorer and its
galaxy) and [SemanticControlKnob](https://github.com/anttiluode/SemanticControlKnob) (the knob on
FLUX.2 klein).

**Status:** the plumbing is tested with tiny random models only. It has not been run on the real weights, so
how the pictures look, how the explorer behaves and how fast it goes are still unknown.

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
InnerSpace. `flux_knob.py` and `img_knob.py` come unchanged from SemanticControlKnob.

MIT licence. FLUX.2 klein 4B and Qwen3 are Apache 2.0.
