# kitchen-tools-domain-shift

DSSC5113 Deep Learning, final project, Option A.
An image classifier for 11 kitchen tools, trained on web photos and tested on my own phone photos.

The research question, hypothesis, plan and test set were written and pushed **before any model was trained**
(commit `8ae4f0e`, tag `testset-v1`). The phone test set was evaluated once, at the end (`results/eval_log.csv`).

| step | commit |
|---|---|
| test set, research question, hypothesis, plan, code | `8ae4f0e` (tag `testset-v1`) |
| training data: manual check, cleaning, train/val split | `825c65a` |
| training: 9 runs, validation results only | `3c768fd` |
| evaluation on the phone set (once) and analysis | `d04b419` |

**Demo:** `python src/predict.py <photo or folder>` (setup in `HOW_TO_RUN.md`).
**Weights:** [release v1.0](https://github.com/Kombokonina/kitchen-tools-domain-shift/releases/tag/v1.0)
(all 9 runs; the demo downloads its model by itself).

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

Labeled examples of the hard cases:

| spoon (gray serving spoon) | spatula (green, spoon-shaped) | ladle |
|---|---|---|
| <img src="testset/images/spoon_flash_5.jpg" height="150"> | <img src="testset/images/spatula_flash_5.jpg" height="150"> | <img src="testset/images/ladle_lamp_1.jpg" height="150"> |
| `spoon_flash_5.jpg` | `spatula_flash_5.jpg` | `ladle_lamp_1.jpg` |

### Known deviations

- The planned daylight batch was shot at dusk instead, because there was too little daylight.
- One tongs photo (dusk, wooden board, far) is lit by the fridge light.
- Two photos show scissors and the garlic press closed where the plan said open.
- Three planned shots were missed in the first session and taken on 18 December with the same setup
  (grater: lamp, mat, far; tongs: dim, cluttered counter, tilt; scissors: flash, towel, far).

## Training data

Web photos from [Wikimedia Commons](https://commons.wikimedia.org) with free licenses
(mostly CC BY-SA, CC0, CC BY and public domain), downloaded through the official MediaWiki API
(`src/fetch_commons.py`), not by scraping web pages. The script sends a User-Agent with the project name and link
and pauses between requests, as the Wikimedia API rules ask. No synthetic or generated images are used anywhere.
The first pass gave few useful images of garlic presses, peelers and tongs, so a second pass
searched for other names of these tools, mostly German and French (`EXTRA_QUERIES` in `src/sources.py`).
It did not help much: only 7 of its 288 images were kept (3 peelers, 3 tongs, 1 garlic press).
Every image keeps its license, its page link and, when the page gives one, its author (`data/splits.csv`).
Every downloaded image was checked by eye on contact sheets (`src/review_sheets.py`; the first pass was done with
an AI assistant, see AI use; `--kept` draws only the kept images) and removed (`data/review/drop.txt`) if:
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

## Results

Macro-F1, mean ± standard deviation over 3 seeds. Phone set: 264 photos, 24 per class.
Chance level for 11 balanced classes is about 0.09.

| model | val (web) | phone | drop: val - phone [95% CI] |
|---|---|---|---|
| small CNN from scratch | 0.301 ± 0.054 | 0.120 ± 0.013 | 0.180 [0.123, 0.234] |
| ResNet-18, fine-tuned | 0.589 ± 0.018 | 0.357 ± 0.012 | 0.232 [0.155, 0.300] |
| ResNet-18, stronger color augmentation | 0.639 ± 0.045 | 0.392 ± 0.005 | 0.246 [0.166, 0.318] |

- **Main comparison** (paired bootstrap over the same 264 phone photos, 10,000 rounds):
  ResNet-18 minus scratch CNN = **0.237, 95% CI [0.187, 0.281]**.
- **Extra experiment:** stronger color augmentation minus normal ResNet-18 = 0.035, 95% CI [0.007, 0.064].
- Per-seed values: `results/compare_*.json`. Every run: `experiments.csv`.

### Hypotheses

1. **Supported.** ResNet-18 beats the scratch CNN on the phone set and the interval excludes 0.
2. **First part supported, second part not.** Both models drop on the phone photos (both drop intervals
   exclude 0), but the scratch CNN does not drop more:
   0.180 for the scratch CNN, 0.232 for ResNet-18. The difference of the drops (ResNet-18 minus scratch) is 0.051,
   95% CI [-0.029, 0.133], so neither model drops clearly more.
   (Note added after the results: in relative terms the scratch CNN loses more, 60% of its val score vs 39%,
   but it is already close to chance on the phone set, so it has little room to fall.)
3. **Partly supported.** For both ResNet-18 models phone ECE stays high after temperature scaling
   (0.242 → 0.186 and 0.238 → 0.189, while val ECE after T is about 0.1), so they stay overconfident on the phone
   photos. But temperature scaling lowered val ECE only for ResNet-18 (0.126 → 0.108); for the stronger-augmentation
   model it stayed the same and for the scratch CNN it went up (0.107 → 0.122). T is fitted to minimize NLL, not ECE,
   and val has only 175 images. The scratch CNN's low phone ECE after scaling (0.079) is a special case,
   see Calibration.
4. **Weakly supported, with surprises** (ResNet-18, `figures/breakdown.png`). Dusk is the hardest light
   (accuracy 0.33 vs 0.42 under the lamp), but dim light (0.37) is no harder than flash (0.37).
   Far (0.23), side (0.31) and odd (0.32) are the hardest views,
   but the differences are small and the errors are spread over all conditions: of the 164 errors of
   `resnet18_main_s0`, 46 are in dusk light and 38 under the lamp; 33 are far views and 20 tilted views.
   The look-alike part holds only one way: the gray ladle was never recognized (0 of 72 photo predictions over
   3 seeds; 44 times it was called spoon), while the gray serving spoon (8 photos, 24 predictions) was right
   only 7 times but was called ladle just twice (spatula 10 times). Not expected: 8 of the 23 errors on photos taken in the hand are
   called scissors, and 68 of the 164 errors are predicted as spatula.

**Extra experiment:** the expectation (a smaller drop) is not supported. Stronger color augmentation raised
phone macro-F1 a little, but it raised val macro-F1 as well, so the drop stayed the same (0.246 vs 0.232;
difference of the drops 0.014, 95% CI [-0.033, 0.060]).

### Calibration (temperature fitted on val only)

| model | T | val ECE before → after | phone ECE before → after |
|---|---|---|---|
| small CNN from scratch | 1.86–2.20 | 0.107 → 0.122 | 0.197 → 0.079 |
| ResNet-18 | 0.87–1.42 | 0.126 → 0.108 | 0.242 → 0.186 |
| ResNet-18, stronger color augmentation | 1.07–1.28 | 0.095 → 0.094 | 0.238 → 0.189 |

ECE with 15 bins, mean over seeds (`results/calibration.csv`). The reliability diagrams
(`figures/reliability_*.png`) pool the 3 seeds, so their ECE values differ a little from the table.
The scratch CNN reaches a low phone ECE only because it becomes unsure about everything: after scaling (T about 2)
its mean confidence on the phone photos is about 0.2 and its accuracy about 0.13. A low ECE alone does not mean a good model.

### Selective prediction

The threshold was chosen on val as planned: the lowest confidence at which accuracy on the answered val images is
still at least 97%. For ResNet-18 this needs a confidence of about 0.95–0.997, so the model answers only
2–7% of the val images and 1–8% of the phone photos (accuracy on those few phone photos, 2 to 22 per run: 0.80–1.00).
The scratch CNN answers no phone photo at all (and at most 1 val image). The coverage–accuracy curves (`figures/coverage_*.png`) show that the
confidence ranking still helps on the phone set (the most confident photos are right more often), but at every
coverage phone accuracy is far below val accuracy (area under the risk–coverage curve, ResNet-18: 0.17 on val,
0.41 on phone). A threshold set on web data does not carry over to the phone photos.

### Error analysis

- `figures/failure_gallery.png`: 24 phone-set errors of `resnet18_main_s0` (the run of the main ResNet-18 model with
  the best val macro-F1), checked by eye and grouped by cause: look-alike class, light, view, background
  (`results/error_causes.csv`). The 24 were picked to show each cause clearly, so they are not a random sample;
  `figures/breakdown.png` covers all photos. All 164 errors with a suggested cause: `results/errors_resnet18_main_s0.csv`.
  (The demo uses another run, `resnet18_strongaug_s2`, because it has the best val macro-F1 of all 9 runs.)
- `figures/breakdown.png`: phone accuracy by light, view, background and class.
- `figures/confusion_resnet18_main_s0.png`: confusion matrix.
- No label errors were found in the test set (all 264 labels were checked by eye on contact sheets).
- Likely reason for the big drop: the web photos of a class share one style that the phone photos do not have.
  Most web forks (at least 50 of 59, by their titles) and many spoons and ladles are old silver objects photographed
  in museums, while many web spatulas are modern plastic or silicone tools. The phone photos show modern tools, so the model leans toward spatula.

### Negative results

1. The scratch CNN does not drop more than ResNet-18 (hypothesis 2; difference of drops 0.051, CI [-0.029, 0.133]).
2. Stronger color augmentation did not reduce the domain drop (difference 0.014, CI [-0.033, 0.060]).
3. Temperature scaling fitted on val did not fix calibration on the phone set, and for the scratch CNN val ECE went up.
4. The pre-registered 97% target gives a threshold that answers almost no phone photos.
5. Openverse could not be used as a data source (blocked after 10 anonymous requests).
6. The second search pass with other names of the tools gave only 7 usable images out of 288.

### Limitations

- Small and noisy web training set: 876 images after cleaning; garlic press has 21 and tongs 33.
- The same val split (175 images) chose the best epoch, the temperature and the threshold, so val numbers are a
  little optimistic and the drop a little overestimated. The phone set was not used for any choice.
- One kitchen, one phone, one photographer, and only 22 physical items (ladle, scissors and garlic press are one
  item each; the forks are one set). The bootstrap treats the 264 photos as independent, so the intervals describe
  this test set, not other kitchens or other items. They also resample photos, not training runs:
  the spread between seeds is the ± sd.
- Val has only 3 garlic press and 6 tongs images, so per-class val numbers for them are very noisy.
  In about 5% of bootstrap rounds a class is missing from the val sample (almost always garlic press), and
  macro-F1 then averages over the classes in the sample. Two other rules for this case move the drop intervals
  by less than 0.005 (`src/f1_rule_check.py`). The phone set always has all 11 classes, so the main comparison
  does not change.
- The center crop at test time can cut the ends of long tools.

## AI use

I thought out and led the project: choosing the topic, classes, and items, capturing all 264 test photos, verifying the test labels and retained web images, running every script locally on my PC, evaluating the results, and making all final decisions. Throughout the process, I used Claude (Anthropic) as a supporting tool to help plan the experiments and photo schedule, write code, flag candidate web images for removal from contact sheets, select examples for the failure gallery, and draft sections of the README and report.

## Reproducibility

- Package versions: `requirements.txt` (Python 3.13). Training PC: Windows, NVIDIA RTX 3080.
- Every training run writes its settings (`runs/<run>/config.json`), its per-epoch curve (`epochs.csv`)
  and one line in `experiments.csv` with the exact command, seed, git commit, Python, PyTorch and GPU.
- Training stops early when val macro-F1 has not improved for 15 epochs (scratch CNN) or 7 epochs (ResNet-18);
  the best epoch is kept. These values were set in `src/train.py` before training.
- All 9 planned training runs finished. No run was repeated, dropped or added after seeing results
  (`experiments.csv` also records failed runs, with status `failed`).
- Seeds are fixed (Python, NumPy, PyTorch, data loader workers). GPU training can still differ very slightly
  between two runs with the same seed, which is one more reason to report 3 seeds.

## Repository

- `src/`: all code. `HOW_TO_RUN.md`: the commands, in order, and the one-command demo.
- `testset/`: the phone test set (frozen, tag `testset-v1`).
- `data/splits.csv`: the web images with source, author and license. The images themselves are not in the repo.
- `experiments.csv`: every training run (a failed run would be logged too; none failed).
- `runs/`: settings, training curves and saved predictions of every run (weights are in the GitHub release).
- `results/`, `figures/`: final numbers and plots.
