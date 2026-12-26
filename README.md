# Predicting the age of human cortical cultures from MEA spike trains

Can a neural network tell how old a human stem cell-derived cortical network is
from its spiking activity alone? This project answers the question with PyTorch
and public microelectrode array (MEA) recordings.

I use it to learn PyTorch step by step, on the type of data I worked with in my
master's thesis. **Work in progress:** the final test has not been run yet.

## Results so far

Mean absolute error in days, on recordings from 3 to 66 days in vitro (DIV):

| Model | Unseen well | Unseen day |
|---|---|---|
| Always the mean age | 16.5 | 16.8 |
| Linear regression, 6 features | 8.1 | 8.5 |
| **Small neural network (MLP), 6 features** | **4.5** | **5.3** |

- *Unseen well*: each of the 6 wells is left out once.
- *Unseen day*: each of the 19 recording days is left out once, so the model must
  predict an age it has never seen.

The MLP is better than the linear model in all six wells. Activity rises and falls
with age, and a straight line cannot follow that.

![Error of the MLP at each age](figures/error_by_age.png)

The error is largest at DIV 48. On that day bursts and synchrony drop in all wells
at once, which suggests an effect of the recording session.

## Data

Spike times from [Kapucu et al. (2022)](https://doi.org/10.1038/s41597-022-01242-4),
recorded with an Axion Maestro system (64 electrodes per well, 10-minute
recordings) and released under CC BY 4.0
([G-Node repository](https://doi.org/10.12751/g-node.wvr3jf)).

| Plate | Wells | DIV | Role |
|---|---|---|---|
| hPSC_MEA1 | 6 | 3–66 (19 days) | Cross-validation |
| hPSC_MEA2 | 6 | 3–66 (19 days) | Final test: new plate, same differentiation batch |
| hPSC_MEA4 | 6 | 21, 24, 28 | Final test: different differentiation batch |

## Method

1. Remove noisy electrodes and duplicate spikes, then count spikes in 100 ms bins.
2. Describe each recording with 6 features: firing rate, active electrodes, how
   firing is spread over electrodes and over time, and synchrony.
3. Train an MLP with one hidden layer of 32 neurons. A separate validation group
   decides when to stop.
4. Compare it with simple baselines, always on data not used for training or for
   stopping. Results are averaged over 3 random seeds.

## Limitations

- There are only six wells in cross-validation, all from one plate and one
  differentiation batch. The results do not yet show that the model works on other
  cultures.
- Age and recording session go together. The test on unseen days reduces this
  problem but does not remove it.
- MEA1 and MEA2 were recorded in parallel, so they may share session effects. MEA4
  is more independent, but covers only three ages.

## Notebooks

1. [Tensors, gradients and a first training loop](notebooks/01_training_loop.ipynb)
2. [A first neural network](notebooks/02_first_neural_network.ipynb)
3. [How good is the model, really?](notebooks/03_evaluation.ipynb)

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py   # about 210 MB
pytest
python scripts/evaluate.py        # prints the table and saves the figure
```

## Next steps

- A 1D convolutional network on the activity over time, without hand-made features
- The final test on MEA2 and MEA4
