# GPU tester

**Is this GPU any good?** Try it on yours: **[gpu-tester.pages.dev](https://gpu-tester.pages.dev)**

[![The GPU tester website catching one flipped bit](docs/screenshot.png)](https://gpu-tester.pages.dev)

A GPU can run cool, report no errors, and still give you a wrong answer. This project looks for that. It's an experiment.

## The website

The page gives your GPU some maths through WebGPU, and your CPU checks every answer. Click any square to flip one bit and see it get caught. The test runs in your browser and sends no results anywhere. The site counts visits and opened links anonymously, as described in [ANALYTICS.md](ANALYTICS.md).

It also shows 68 cloud GPUs I measured: how long each had been on, its memory errors, and whether heat had slowed it down.

It's plain HTML, CSS and JavaScript, with no build step:

```sh
python3 -m http.server 4230 --directory site
```

Then open http://localhost:4230.

## gpucheck

A longer test for an NVIDIA GPU you rent or own. It takes about a minute and asks three questions:

- **History:** what has this card been through?
- **Speed:** is it as fast as others of its model?
- **Answers:** does it get the maths right?

It needs `nvidia-smi` and a CUDA build of PyTorch.

```sh
pip install torch numpy nvidia-ml-py
python gpucheck/gpucheck.py
```

To check that it can catch a fault, flip one bit on purpose:

```sh
python gpucheck/gpucheck.py --plant sort
```

## Limits

- A pass is not proof. Some faults take hours to show up.
- It has only caught faults I planted. I haven't tested it on a GPU known to be broken.
- Reference answers exist only for the T4 and the A100 40GB, from 2 and 3 cards.

## What's here

| Folder | What it is |
|---|---|
| `site/` | The website |
| `gpucheck/` | The NVIDIA test, and a script to run it on [Modal](https://modal.com) |
| `probes/` | The scripts that measured the 68 cards and prepared them for the website |

The raw readings aren't included because they contain GPU serial numbers. `gpucheck/test_gpucheck.py` and `probes/site_cards.py` need them, so those two won't run from a fresh copy.

The fonts are JetBrains Mono and Geist. Their licenses are in `site/FONT-LICENSES.txt`. `site/posthog-1.455.0.js` is a copy of [posthog-js](https://github.com/PostHog/posthog-js), with its license beside it.
