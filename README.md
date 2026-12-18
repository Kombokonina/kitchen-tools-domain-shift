# kitchen-tools-domain-shift

DSSC5113 Deep Learning, final project, Option A.
An image classifier for 11 kitchen tools, trained on web photos and tested on my own phone photos.

> Draft. The research question, hypothesis and test set below were written and pushed
> **before any model was trained** (see the commit history and the tag `testset-v1`).

## Research question

How much does macro-F1 drop when a kitchen-tool classifier trained on web photos is tested on my own
phone photos, and does an ImageNet-pretrained ResNet-18 lose less than a small CNN trained from scratch?

## Hypothesis (written before the experiments)

1. The fine-tuned ResNet-18 gets a higher macro-F1 than the scratch CNN on the phone test set,
   and the 95% paired bootstrap interval of the difference does not include 0.
2. Both models score lower on the phone photos than on the web validation split.
   The drop is larger for the scratch CNN.
3. Temperature scaling fitted on the validation split lowers validation ECE,
   but phone-set ECE stays high: the models stay overconfident on the new domain.
4. Most phone-set errors come from dim and dusk light, far and unusual views,
   and look-alike pairs (the gray serving spoon vs the ladle).

## Plan for the experiments (written before training)

- Models: a small CNN trained from scratch (4 conv blocks, about 1.2M parameters) and ResNet-18
  pretrained on ImageNet with all layers fine-tuned (backbone lr 1e-4, new head lr 1e-3).
- Same data, augmentation and input size (224) for both. AdamW, cosine schedule, batch 32.
  Cross-entropy loss with class weights (inverse class frequency in the training split): the classes have
  different numbers of web images, and macro-F1 counts every class equally.
  Scratch CNN: lr 1e-3, up to 60 epochs. ResNet-18: up to 20 epochs.
  The epoch with the best validation macro-F1 is kept.
- 3 seeds (0, 1, 2) per model. Results are the mean ± standard deviation over seeds.
- Main metric: macro-F1 on the phone test set.
- Main comparison: ResNet-18 minus scratch CNN on the phone set, paired bootstrap over the
  same phone photos (10,000 rounds), 95% percentile interval.
- Domain drop: validation macro-F1 minus phone macro-F1, with val and phone resampled independently.
- Calibration: one temperature per run, fitted on validation only. ECE (15 bins) before and after,
  on validation and on the phone set.
- Selective prediction: the confidence threshold is chosen on validation so that accuracy on the
  answered validation images is at least 97%. The same threshold is then used on the phone set.
- Extra experiment: ResNet-18 with stronger color augmentation (stronger color jitter, random grayscale, blur),
  3 seeds, compared with the normal ResNet-18 in the same way. Expectation: a smaller drop on the phone set.
- All choices are made on validation data. The phone set is evaluated once, at the end
  (`src/evaluate.py`); every evaluation is logged in `results/eval_log.csv`.

## Classes

fork, spoon, knife, ladle, spatula, tongs, peeler, grater, rolling_pin, scissors, garlic_press

## Test set (my phone photos)

- Folder `testset/`: `images/` and `test_labels.csv`. Built by `src/make_testset.py`
  from the original photos and `testset/source_labels.csv`.
- 264 photos, 24 per class, 66 per light condition. Phone: iPhone 13 Pro Max.
  Shot at home on 15 and 16 December 2026; three missed shots were added on 18 December.
  The copies keep the capture date and camera model. There is no location data.
- 4 light conditions: `lamp` (normal kitchen light), `dim` (one weak lamp), `flash` (phone flash on),
  `dusk` (evening window light, the phone's night mode switched on by itself).
- 6 backgrounds: clean table, cluttered counter, striped towel, in the hand, drying mat, wooden board.
- 6 views: top, side (low), tilt (about 45°), close, far, odd (partly covered, cut by the frame edge or flipped).
  Every background gets a different view in each light, so background and view are not tied together.
- Several real items per class: 3 spoons, 3 knives, 3 spatulas, 3 tongs, 2 peelers, 2 graters, 2 rolling pins.
  Ladle, scissors and garlic press are one item each, shown in two states (open/closed, bowl up/down).
  The forks are one set of identical forks.
- `source_labels.csv` lists every original photo, including the 4 that were left out and why
  (2 light-test shots and 2 repeated shots).

### Labeling rules

- spoon: a shallow bowl in line with the handle. ladle: a deep round bowl bent toward the handle.
- spatula: any flat tool for turning or scraping.
- The gray silicone serving spoon is labeled **spoon**. It is kept on purpose as a hard case:
  it looks a lot like the ladle (same set, same colors).
- The green silicone spoon-shaped spatula is labeled **spatula**.
- A one-handled wooden pin (too long for a masher, not a real rolling pin) was not used.

### Known deviations

- The planned daylight batch was shot at dusk instead, because there was too little daylight.
- One tongs photo (dusk, wooden board, far) is lit by the fridge light.
- Two photos show scissors and the garlic press closed where the plan said open.
- Three planned shots were missed in the first session and taken on 18 December with the same setup
  (grater: lamp, mat, far; tongs: dim, cluttered counter, tilt; scissors: flash, towel, far).

## Training data

Web photos from [Wikimedia Commons](https://commons.wikimedia.org) with free licenses
(CC0, public domain, CC BY, CC BY-SA), downloaded through the official MediaWiki API (`src/fetch_commons.py`).
The first pass gave few useful images of garlic presses, peelers and tongs, so a second pass
searched for other names of these tools, mostly German and French (`EXTRA_QUERIES` in `src/sources.py`).
Every image keeps its author, license and page link; the full list is in `data/splits.csv`.
Images were checked by hand on contact sheets (`src/review_sheets.py`) and removed (`data/review/drop.txt`) if:
the image is not a photo (drawing, scan, painting); the tool is not the main object or is hard to see;
it shows several different tools, so one label would be wrong; or it is another object with the same name
(for example a foundry ladle, a hill called Ladle Hill, or garlic at a market).
Exact duplicates and images found under two different classes were removed. Near-duplicates (pHash distance <= 8),
images by the same author and numbered series with the same title (for example one museum's catalog photos)
form groups. A group is never split between train and val, and at most 15 images per group and class are kept.
The split is about 80% train / 20% val, with roughly the same class balance in both (StratifiedGroupKFold).
`leakage_check.txt` checks that no web image is a copy of a test photo. It flagged one pair
(pHash distance 8): a test photo of a rolling pin and a museum photo of a ladle. Checked by eye, they are
different pictures, so there is no leak.

After the manual check and cleaning: 876 web images, 701 train and 175 val.
The smallest classes are garlic press (21 images, 3 in val) and tongs (33, 6 in val).

Openverse was tried first (`src/fetch_openverse.py`), but its API blocked anonymous requests for 24 hours
after 10 calls, so those images are not used.

## Reproducibility

- Package versions: `requirements.txt` (Python 3.13). Training PC: Windows, NVIDIA RTX 3080.
- Every training run writes its settings (`runs/<run>/config.json`), its per-epoch curve (`epochs.csv`)
  and one line in `experiments.csv` with the exact command, seed, git commit, Python, PyTorch and GPU.
- Seeds are fixed (Python, NumPy, PyTorch, data loader workers). GPU training can still differ very slightly
  between two runs with the same seed, which is one more reason to report 3 seeds.

## Repository

- `src/`: all code. `HOW_TO_RUN.md`: the commands, in order, and the one-command demo.
- `testset/`: the phone test set (frozen, tag `testset-v1`).
- `data/splits.csv`: the web images with source, author and license. The images themselves are not in the repo.
- `experiments.csv`: every training run, including failed ones.
- `runs/`: settings, training curves and saved predictions of every run (weights are in the GitHub release).
- `results/`, `figures/`: final numbers and plots.
