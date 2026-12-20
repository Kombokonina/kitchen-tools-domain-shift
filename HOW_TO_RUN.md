# How to run (Windows, PowerShell)

Run all commands from the repository folder. On the training PC the Python environment
lives one folder up (`..\.venv`); on another computer see "Laptop setup" at the end.

```
$py = "..\.venv\Scripts\python.exe"
```

## Demo (one command)

```
& $py src\predict.py testset\images\spoon_lamp_1.jpg
```

Any photo or folder works. The weights are downloaded on first use (link in `weights.json`):
`resnet18_strongaug_s2`, the run with the best val macro-F1 of all 9 runs.
All 9 trained models are in the GitHub release `v1.0`; `--run <run>` downloads the one it needs.
The model answers "not sure" when its confidence is below the threshold chosen on validation; it still shows its top 3 guesses.

## Live changes (nothing is retrained, no file is overwritten)

```
& $py src\predict.py testset\images\spoon_lamp_1.jpg --threshold 0.5   # answer more often
& $py src\predict.py testset\images\spoon_lamp_1.jpg --temperature 1   # no temperature scaling
& $py src\predict.py testset\images\spoon_lamp_1.jpg --run scratch_main_s0
& $py src\whatif.py --threshold 0.5     # how many val and phone photos it answers, how many are right
& $py src\whatif.py --temperature 1     # ECE without temperature scaling
& $py src\whatif.py --run resnet18_main_s0
```

`whatif.py` only reads the saved predictions in `runs\<run>\` and also prints macro-F1, accuracy and ECE,
so every reported number of a run can be checked from them.

## Data

```
# 1. build the frozen test set from the original phone photos (once, before anything else)
& $py src\make_testset.py --originals ..\originals

# 2. training images from Wikimedia Commons (about an hour; run again to continue),
#    then a second pass with other names for garlic press, peeler and tongs
& $py src\fetch_commons.py
& $py src\fetch_commons.py --extra

# 3. contact sheets for a manual check; bad images go to data\review\drop.txt
& $py src\review_sheets.py

# 4. clean, remove duplicates, split train/val, check for copies of test photos
& $py src\clean_split.py
```

## Training (validation data only)

```
foreach ($s in 0,1,2) {
    & $py src\train.py --model scratch --seed $s
    & $py src\train.py --model resnet18 --seed $s
    & $py src\train.py --model resnet18 --seed $s --tag strongaug --strong-aug
}
```

Every run goes to `runs\<model>_<tag>_s<seed>\` and gets one line in `experiments.csv`, failed runs too.
`train.py` never opens the phone test set.

## Final evaluation (once, at the end)

```
& $py src\evaluate.py --split phone --tags main strongaug   # checks the test set hashes first
& $py src\calibrate.py                                      # temperature fitted on val
& $py src\selective.py                                      # threshold chosen on val
& $py src\bootstrap.py                                      # ResNet-18 vs scratch, 95% CIs
& $py src\bootstrap.py --a resnet18_strongaug --b resnet18_main
& $py src\gallery.py                                        # errors, breakdown, confusion matrix
```

Outputs: `results\`, `figures\` and `runs\*\phone_predictions.csv`.

## Checks

```
git log --oneline -- testset/                 # one commit (8ae4f0e): the test set was never changed
git diff --stat testset-v1 -- testset/        # prints nothing: the files are the same as at the tag
& $py src\f1_rule_check.py                    # the drop intervals with two other macro-F1 rules
```

`testset\test_labels.csv` keeps the file name, capture time and SHA-256 of each original photo
(`original_file`, `taken`, `sha256_original`), so an original can be matched to its copy:
`certutil -hashfile <photo> SHA256` on Windows, `sha256sum <photo>` on Linux.

## Laptop setup (demo only, CPU is enough)

```
git clone https://github.com/Kombokonina/kitchen-tools-domain-shift
cd kitchen-tools-domain-shift
python -m venv .venv
.venv\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\predict.py testset\images
```

On Linux use `.venv/bin/pip` and `.venv/bin/python`.
