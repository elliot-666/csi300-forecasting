# Experiment notes

## Historical results

The thesis archive contains multiple runs. Two sets of results illustrate why the data cutoff and model selection procedure matter.

### Earlier runs

The training logs record 5,103 daily observations and 5,014 usable windows. The chronological partitions contained 3,509 training targets, 752 validation targets and 753 test targets. These numbers come from separate training and retraining logs, with different training schedules.

| Model | MAE (points) | RMSE (points) | MAPE | R² |
| --- | ---: | ---: | ---: | ---: |
| LSTM | 42.70 | 59.67 | 1.10% | 0.9797 |
| BiLSTM | 39.58 | 54.50 | 1.02% | 0.9831 |
| CNN-BiLSTM | 37.29 | 50.26 | 0.96% | 0.9856 |
| BiLSTM-AM | 39.08 | 54.30 | 1.00% | 0.9832 |
| CNN-BiLSTM-AM | 39.79 | 63.02 | 1.01% | 0.9774 |

The CNN-BiLSTM row comes from a retraining run. The CNN-BiLSTM-AM row comes from a five-seed search that used test R² to select a seed. This makes the comparison exploratory.

### Later sample

The later data file contains 5,120 rows through 8 May 2026. The 60-day moving average removes 59 initial rows. A further 30 observations form the first input window, leaving 5,031 targets. The split produces 3,521 training, 755 validation and 755 test targets. The test period runs from 23 March 2023 to 8 May 2026.

The following metrics were recomputed from the archived prediction arrays for those 755 targets. MAE and RMSE are in index points. The last row uses the previous trading day's actual close as a simple reference forecast, calculated from the same data.

| Model | MAE (points) | RMSE (points) | MAPE | R² |
| --- | ---: | ---: | ---: | ---: |
| LSTM | 45.36 | 62.09 | 1.15% | 0.9799 |
| BiLSTM | 39.79 | 55.29 | 1.02% | 0.9840 |
| CNN-BiLSTM | 38.29 | 52.12 | 0.97% | 0.9858 |
| BiLSTM-AM | 36.77 | 53.42 | 0.93% | 0.9851 |
| CNN-BiLSTM-AM | 37.45 | 50.85 | 0.95% | 0.9865 |
| Previous close | 28.87 | 42.46 | 0.73% | 0.9906 |

Among the neural models, BiLSTM-AM had the lowest percentage error and CNN-BiLSTM-AM had the lowest RMSE in the later archive. Carrying the previous close forward produced smaller errors than any of the five neural models. The high R² values partly reflect how similar successive index levels are.

## Running the published code

The original loader fitted normalization parameters across the whole series. Some exploratory runs also compared seeds on the test set. Both choices can bias the reported errors. The historical scores above are included for context and will differ from a fresh run.

The published loader fits scalers on training inputs and targets only. The shared training script uses seed 42, Adam, a learning rate of 0.001 and at most 100 epochs. It stops after 15 epochs without a lower validation loss. All five models use the same chronological split.

For a new comparison, run `python train.py --model all` and inspect `output/metrics_summary.json`. For a previous-close reference, align the last N actual closes with the preceding N closes, where N equals the test size.

```python
import numpy as np
import pandas as pd
from utils.metrics import evaluate_all

close = pd.read_csv("data/hs300_processed.csv")["close"].to_numpy()
with np.load("output/LSTM_predictions.npz") as run:
    n = len(run["y_true"])
    np.testing.assert_allclose(close[-n:], run["y_true"], atol=0.002)
print(evaluate_all(close[-n:], close[-n-1:-1]))
```

Two optional scripts reproduce parts of the tuning workflow. Each overwrites its model's checkpoint, predictions and metric entry. Save the original run first.

- `train_cnn_bilstm_am.py` trains the hybrid model at a learning rate of 0.0005 with a longer patience of 25 epochs.
- `retrain_bilstm_am.py` tries six seeds, selects the checkpoint with the lowest validation loss and evaluates that checkpoint once on the test set.
