# Exposure therapy situation models

Simulation code for a model of what exposure therapy changes and why its effects sometimes fade. It accompanies a manuscript in preparation; a reference will be added here when a preprint is available.

## The model in brief

A person holds *situation models*. Each one is an inferred situation that carries expectancies about what happens if the person acts, and options are chosen by expected utility across the person's goals.

- **Which situation is this?** Each occasion is assigned to an existing situation or to a new one, under a Chinese restaurant process prior. The evidence has two parts: how well the setting matches, and how probable the outcome is.
- **Adding versus rewriting.** A harmless approach that is credited to the feared situation revises its expectancy of harm. One that is credited to a new situation leaves the feared situation as it was.
- **Credit to safety behaviors.** Harm follows approach with probability `w * (1 - u)`, where `w` is the strength of the cue and `u` the preventive power attributed to a safety behavior. The more power the behavior is credited with, the less a harmless outcome says about the cue.
- **Time pressure.** With little time, retrieval starts at a situation drawn in proportion to how much its content has been used and takes only a few adjustment steps toward the posterior (anchoring and adjustment). With no steps the weights follow use alone; with many they equal the posterior.

The posterior over groupings of occasions is approximated with a particle filter in `gdsm.py` and computed exactly in `gdsm_alt.py`.

## Running it

Requires Python 3.8 or later and NumPy.

```
pip install -r requirements.txt
python3 simulations/gdsm.py            # the four simulations; writes figures/data/*.dat
python3 simulations/gdsm.py --check    # also runs the sensitivity analysis
python3 simulations/gdsm_alt.py        # the same model computed exactly, then alternative forms
```

Each script takes about a quarter of a minute. The random seed of `gdsm.py` is fixed and `gdsm_alt.py` uses no random numbers, so the output is the same every time.

`gdsm_alt.py` does two things. It checks `gdsm.py` against an exact computation (the two agree to within the sampling error of the particle filter). And it reruns the simulations under other forms, to show which results depend on choices the model leaves open: situations that learn their typical settings from counts, expectancies whose learning rate falls with the evidence behind them, new situations that inherit what the feared situation predicted, and three other readouts under time pressure. It prints its tables; `--out DIR` also writes them as `.dat` files.

## What it produces

| File in `figures/data/` | Simulation |
|---|---|
| `revision.dat` | Revision of the feared situation's expectancy after a course of exposure, by size of the violated expectancy and by similarity of the setting |
| `credit.dat` | Expectancy of harm for unprotected approach after harmless approaches made with a safety behavior, by the preventive power attributed to the behavior |
| `routes.dat` | Avoidance and expectancy of harm, with time and under time pressure, after a course that added a situation and after one that rewrote the feared one |
| `devaluation.dat` | Avoidance under time pressure as the value at stake is lowered, compared with a response-strength alternative |
| `novel.dat` | Expectancy and avoidance in a setting unlike both the feared setting and the treatment setting |
| `gradual.dat` | Check against gradual versus standard extinction schedules |
| `sensitivity.dat` | Share of a course credited to the feared situation, with one parameter changed at a time |
| `pressure.dat` | Avoidance under time pressure, by the number of adjustment steps and the strength of the old content |

The last two files are written only with `--check`.

`figures/figure3.tex` draws the figure from these files (pgfplots; compile with `xelatex figure3.tex` from the `figures` folder). `figures/figure3.pdf` is the compiled figure.

## What the simulations do and do not show

All parameter values are illustrative. Nothing is fitted to data. The simulations show which claims follow from the model's equations for the forms and values used, and the sensitivity analysis and the alternative forms show where they stop following. They do not show that people infer situations in this way.

Two results held in every version examined: less of a course of exposure is credited to the feared situation the less its setting resembles the feared one, and after a course that rewrote the feared situation time pressure brings nothing back. Where a larger violation of expectancy helps and where it hinders did not: that pattern moved, and under one form reversed.

Five simplifications matter when reading the results:

- The typical setting of a situation is fixed when the situation is founded and does not broaden with experience (`gdsm_alt.py` relaxes this).
- The prior over situations does not depend on elapsed time, so the model cannot produce spontaneous recovery.
- A situation that has just been founded starts from a fixed expectancy of one half, so a sufficiently novel setting brings avoidance back whatever was learned before.
- Credit given to a safety behavior and the inference about situations are simulated separately.
- The value of the information that approach would yield is not part of the choice.

The effect of time pressure also rests on an assumption: what comes to mind first is selected by how much it has been used and not by the present setting. When the setting selects it, the effect nearly disappears.

The parameters and their meanings are listed at the top of `simulations/gdsm.py`.

## Changes

December 2026. Time pressure is now modeled as anchoring and adjustment. In the first version the weights were proportional to `posterior**tau * strength**(1 - tau)`. That form flattens the posterior as well as weighting it by use, and it restored avoidance even when the old content was the less practiced. It is kept in `gdsm_alt.py` as one of the alternatives. The learning model is unchanged, and so are `revision.dat`, `credit.dat`, `gradual.dat` and `sensitivity.dat`.
