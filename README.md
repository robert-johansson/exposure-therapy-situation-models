# Exposure therapy situation models

Simulation code for a model of what exposure therapy changes and why its effects sometimes fade. It accompanies a manuscript in preparation; a reference will be added here when a preprint is available.

## The model in brief

A person holds *situation models*. Each one is an inferred situation that carries expectancies about what happens if the person acts, and options are chosen by expected utility across the person's goals.

- **Which situation is this?** Each occasion is assigned to an existing situation or to a new one, under a Chinese restaurant process prior. The evidence has two parts: how well the setting matches, and how probable the outcome is.
- **Adding versus rewriting.** A harmless approach that is credited to the feared situation revises its expectancy of harm. One that is credited to a new situation leaves the feared situation as it was.
- **Credit to safety behaviors.** Harm follows approach with probability `w * (1 - u)`, where `w` is the strength of the cue and `u` the preventive power attributed to a safety behavior. The more power the behavior is credited with, the less a harmless outcome says about the cue.
- **Time pressure.** With little time, the weights given to the situation models are tilted from their posterior probability toward how much each has been used.

The posterior over groupings of occasions is approximated with a particle filter.

## Running it

Requires Python 3.8 or later and NumPy.

```
pip install -r requirements.txt
python3 simulations/gdsm.py            # the four simulations; writes figures/data/*.dat
python3 simulations/gdsm.py --check    # also runs the sensitivity analysis
```

The run takes a few seconds. The random seed is fixed, so the output is the same every time.

## What it produces

| File in `figures/data/` | Simulation |
|---|---|
| `revision.dat` | Revision of the feared situation's expectancy after a course of exposure, by size of the violated expectancy and by similarity of the setting |
| `credit.dat` | Expectancy of harm for unprotected approach after harmless approaches made with a safety behavior, by the preventive power attributed to the behavior |
| `routes.dat` | Avoidance and expectancy of harm, with time and under time pressure, after a course that added a situation and after one that rewrote the feared one |
| `devaluation.dat` | Avoidance under time pressure as the value at stake is lowered, compared with a response-strength alternative |
| `gradual.dat` | Check against gradual versus standard extinction schedules |
| `sensitivity.dat` | Share of a course credited to the feared situation, with one parameter changed at a time |

`figures/figure3.tex` draws the figure from these files (pgfplots; compile with `xelatex figure3.tex` from the `figures` folder). `figures/figure3.pdf` is the compiled figure.

## What the simulations do and do not show

All parameter values are illustrative. Nothing is fitted to data. The simulations show which claims follow from the model's equations for the values used, and the sensitivity analysis shows where they stop following. They do not show that people infer situations in this way.

Three simplifications matter when reading the results:

- The typical setting of a situation is fixed when the situation is founded and does not broaden with experience.
- The prior over situations does not depend on elapsed time, so the model cannot produce spontaneous recovery.
- The value of the information that approach would yield is not part of the choice.

The parameters and their meanings are listed at the top of `simulations/gdsm.py`.
