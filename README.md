# CSI 300 index forecasting with CNN, BiLSTM and attention

**Undergraduate thesis · PyTorch · Time series**

Does a temporal convolution help an LSTM predict the next trading day's close? Does attention add anything once the convolution is in place? This project compares five networks on daily CSI 300 index data. Each forecast uses the previous **30 trading days** and **18 features** per day.

The original experiments found that the model with attention had a higher percentage error than CNN-BiLSTM in one set of runs. The order reversed in a later sample. [Experiment notes](EXPERIMENTS.md) give the scores, sample sizes and limitations of both comparisons.

## Model design

The [hybrid model](models/cnn_bilstm_am.py) applies a one-dimensional convolution across days, then feeds all 30 time steps to a bidirectional LSTM. Additive attention weights the hidden states. A residual connection adds the final state to the weighted sum before a regression head predicts the close. The backward LSTM only sees observations inside the historical window.

| Model | Recurrent layer | Temporal convolution | Attention |
| --- | --- | :---: | :---: |
| LSTM | Forward | — | — |
| BiLSTM | Bidirectional | — | — |
| CNN-BiLSTM | Bidirectional | ✓ | — |
| BiLSTM-AM | Bidirectional | — | ✓ |
| CNN-BiLSTM-AM | Bidirectional | ✓ | ✓ |

The inputs include open, high, low, close, volume, four moving averages, RSI, three MACD series, K/D/J, daily return and 20-day volatility. The [data loader](utils/data_loader.py) orders windows by target date, assigns 70% to training, 15% to validation and 15% to testing, and fits both scalers on the training partition.

## Run locally

Use Python 3.12 in a virtual environment. The commands below use macOS or Linux. On Windows, activate the environment with `.venv\Scripts\activate`.

```bash
git clone https://github.com/elliot-666/csi300-forecasting.git
cd csi300-forecasting
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fetch_data.py
python train.py --model all
python evaluate.py
```

The offline tests use synthetic observations. For a quick end-to-end check, use `python train.py --model all --epochs 1` in place of full training. Run `python visualize_data.py` for exploratory charts. The chart labels use Chinese, so a CJK font such as PingFang SC, SimHei or Noto Sans CJK SC is helpful.

### Data and outputs

- `fetch_data.py` retrieves daily observations from Sina Finance through AKShare for 8 April 2005 to 8 May 2026. Pass `--end-date YYYY-MM-DD` to change the cutoff. An existing local CSV will be replaced.
- To use a local copy, skip the download and supply `data/hs300_daily.csv` with columns `date,open,high,low,close,volume` and one row per trading day.
- `train.py` saves the lowest-validation-loss checkpoint for each model in `saved_models/`. Metrics, training history, predictions and plots go to `output/`. Use a separate output directory for each experiment you want to retain.
- [Training settings](config.py) include the window length, hidden size, learning rate, seed and early stopping patience. [Experiment notes](EXPERIMENTS.md) describe the optional retraining scripts.

This repository contains the research code. Market data, checkpoints and generated files stay local.
