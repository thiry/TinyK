# TinyK

TinyK is a small K interpreter (478 lines of C) used for a reproducible binary OCR experiment (digits 0 vs 1, scikit-learn digits dataset, 64-8-1 MLP).

## Build

```sh
cc -O2 -Wall -Wextra -std=c99 -o tinyk TinyK.c -lm
```

## Run the K MLP

```sh
./tinyk ocr01-data.k ocr01.k
```

Expected output (values may vary slightly for time/RSS):

```text
initial error
0.9765
final error
0.0237087
train accuracy
0.986667
test accuracy
0.983333
```

## Run the Python baseline

Requires Python 3 and scikit-learn (only for dataset loading).

```sh
python3 ocr01.py
python3 ocr01.py infer ocr01-weights.json 0
```

## Files

- `TinyK.c` — TinyK interpreter
- `ocr01.k` — MLP model in K
- `ocr01-data.k` — dataset and deterministic initial weights
- `ocr01.py` — Python baseline (train/infer)
- `digits01.csv` — exported 0/1 digits dataset
- `ocr01-weights.json` — reference trained weights
- `article1.pdf` — article draft

## License

- Code (`TinyK.c`, `ocr01.py`, `ocr01.k`): [MIT](LICENSE) © 2026 Laurent Thiry.
- Article (`article1.pdf`) and dataset files (`digits01.csv`, `ocr01-data.k`, `ocr01-weights.json`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
