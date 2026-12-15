# charts_cnn

An experiment in predicting short-term stock moves from candlestick chart images with a
convolutional neural network (2020).

## How it works

1. `data_prep.py` downloads the NASDAQ symbol list, fetches daily prices from Yahoo Finance
   (2000 to 2020) and renders a candlestick chart (10/30-day moving averages, volume) for each
   quarter of each stock. Each chart is cropped to 259x194 pixels and paired with the price change
   over the quarter's last six trading days, then saved in chunks to `data/npy/`.
2. `model-hyperparams.ipynb` trains a Keras CNN on those images and uses Keras Tuner's
   `RandomSearch` to look for a good number of convolution layers and filter sizes.

## Running

Needs Python 3 with `pandas`, `numpy`, `yfinance`, `pandas-datareader`, `mplfinance`,
`opencv-python` and `tqdm` for data prep, and `tensorflow` and `keras-tuner` for the notebook.

```sh
python3 data_prep.py
```

The notebook's `data_dir` and `model_dir` point at paths on my old machines; change them first.

## Status

Archived experiment, not maintained. `yf.pdr_override()` and the NASDAQ FTP download may no
longer work with current library versions.
