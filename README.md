# Do Spiking Networks Need Diverse Neurons?

[![tests](https://github.com/ahmed-shaaban0/heterogeneous-spiking-networks/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/heterogeneous-spiking-networks/actions/workflows/tests.yml)

*Self-study project, December 2026. The code was written with an AI coding assistant.*

Neurons in the brain forget their input at very different speeds. Artificial spiking networks usually give every neuron the same time constant. Does diversity help a spiking network recognise spoken digits, and does it matter whether the diversity is given or learned?

A recurrent spiking network with 128 neurons is written from scratch in PyTorch and trained on the Spiking Heidelberg Digits. Time constants start equal or mixed, and stay fixed or are learned with the weights.

![Test accuracy of every run at two learning rates](assets/accuracy.png)

## Results

Test accuracy in %, mean of 10 seeds with a 95 % bootstrap interval. The two learning rates tell different stories, so both are shown.

| Time constants | Learning rate 0.005 | Runs that collapse | Learning rate 0.001 | Runs that collapse |
|---|---|---|---|---|
| Equal, fixed | 58.5 [52.8, 64.3] | 10 of 10 | 66.5 [64.4, 68.3] | 0 of 10 |
| Mixed, fixed | 71.0 [68.4, 73.4] | 5 of 10 | 65.6 [59.8, 69.4] | 1 of 10 |
| **Equal, then learned** | **77.8 [76.8, 78.8]** | 0 of 10 | **75.8 [74.6, 77.0]** | 0 of 10 |
| **Mixed, then learned** | **78.2 [76.7, 79.5]** | 0 of 10 | **76.7 [75.8, 77.5]** | 0 of 10 |

- **Learning the time constants helps, always.** It adds 7 to 19 points and wins in all 10 seeds, at both learning rates and from both starting points. It costs only 256 extra parameters on top of 108,544.
- **Fixed diversity mostly buys stability.** At the higher learning rate, mixed neurons beat equal ones by 12.5 points. At the lower rate, where training is mostly stable, no clear difference is left: −0.9 points [−5.5, 2.5], or +1.1 [−0.8, 3.0] without the one seed that collapsed.
- **Once they are learned, the starting point hardly matters.** Mixed minus equal is 0.3 points [−1.5, 2.1] and 1.0 [−0.3, 2.0].
- **A standard GRU is still better.** It reaches 86.0 % with the same number of hidden units, but has three times as many weights and does not spike.

## Why two learning rates?

![Training accuracy of all runs](assets/training_curves.png)

The learning rate of 0.005 had the best mean accuracy on validation data. The training curves then showed that networks with fixed time constants lose what they have learned part of the way through. Comparing only the final numbers would have credited diversity with better *accuracy*, when most of the gap came from failed training. The control uses 0.001, the only tested rate without a collapse on validation data.

This agrees with Perez-Nieves et al. (2021), who also report that learning with heterogeneity is more stable.

A collapse here means that training accuracy falls by more than 5 points from one epoch to the next.

## Learning creates diversity by itself

![Time constants after training](assets/time_constants.png)

Networks that start with identical neurons do not stay that way. From a shared 80 ms, the membrane time constants spread out until the middle 80 % of neurons cover 28 to 182 ms. The peak at 3 ms in the right plot is the lower limit allowed for a time constant.

## Faster and slower speech

![Accuracy on time-warped speech](assets/time_warp.png)

All networks were tested on speech played faster or slower than in training. Every condition loses 7 to 13 points at the fastest speed, so neither diversity nor learned time constants made the networks clearly more robust to speed.

## How it was tested

- **Data.** Spiking Heidelberg Digits: 20 classes, English and German, 700 input channels, 10 ms bins, first second of each recording. The test set includes speakers who are not in the training set.
- **Training.** 50 epochs, batch 256, AdamW, surrogate gradients, random pitch shifts, and a penalty on neurons that fire too much or too little.
- **Fair start.** Within a seed, all conditions share the same initial weights and batch order, so differences are paired by seed.
- **Tuning.** The surrogate width, the learning rate and the 80 ms starting value were chosen on 10 % of the training data. The time constant was chosen for the *equal, fixed* network, which gives the baseline its best chance.

![Validation accuracy against the shared time constant](assets/tau_sweep.png)

**Order of the experiments.** Five seeds at 0.005 were run first, and the collapses showed up there. A learning-rate search on validation data picked 0.005 again, so those runs were kept and extended to ten seeds. The control at 0.001 was added after the test results at 0.005 were known.

## Limits

- One dataset and one small network. The result may differ for other tasks.
- The tuning used only 2 seeds per setting, and 0.005 was the highest rate in the final search. A short earlier test at 0.01 was worse.
- The control is not fully trained after 50 epochs, and one run still collapsed.
- The experiment does not separate *diverse* from *well-chosen* time constants. A single learned value shared by all neurons would test that.
- The GRU has 5 seeds, uses a learning rate of 0.002 and was not tuned.

| File | Content |
|---|---|
| [`hetsnn/model.py`](hetsnn/model.py) | Neurons, surrogate gradient, network, and many networks trained side by side |
| [`hetsnn/train.py`](hetsnn/train.py) | Training, evaluation and time warping |
| [`hetsnn/data.py`](hetsnn/data.py) | Download and binning of the spike data |
| [`results/statistics.json`](results/statistics.json) | Every mean, interval and paired difference |

## Run it

```bash
pip install -r requirements.txt
pytest
python scripts/run.py --cond hom_fixed het_fixed hom_learned het_learned --seeds 10
python scripts/run.py --cond hom_fixed het_fixed hom_learned het_learned --seeds 10 --lr 1e-3 --out control_lr_0.001
python scripts/run.py --cond gru --seeds 5 --lr 2e-3
python scripts/analyze.py
```

The first run downloads the data. Several networks are trained at once in a single tensor program, so 10 seeds of one condition take about 10 minutes on a 4 GB laptop GPU. If memory runs out, pass one condition at a time. The tests check the membrane against its exact solution and that training side by side gives the same result as training alone.

## References

- Perez-Nieves et al., [Neural heterogeneity promotes robust learning](https://doi.org/10.1038/s41467-021-26022-3), Nature Communications, 2021
- Cramer et al., [The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks](https://arxiv.org/abs/1910.07407), 2020
- Zenke and Ganguli, [SuperSpike: Supervised Learning in Multilayer Spiking Neural Networks](https://arxiv.org/abs/1705.11146), 2018

MIT licence.
