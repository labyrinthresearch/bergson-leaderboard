# bergson-leaderboard

Published at https://labyrinthresearch.github.io/bergson-leaderboard/ (`index.html`, served by GitHub Pages).

Dot plots of the [Bergson finetuning leaderboard](https://bergson.readthedocs.io/en/latest/leaderboard.html):
LDS and proponent QLD per attribution method, with 95% CIs, colored by method family.
The QLD plot overlays the per-token QLD results on a log axis.

```bash
python update_data.py         # writes data.json from the leaderboard on bergson's main branch
pip install matplotlib
python leaderboard_plots.py   # writes figures/lds_leaderboard.png and figures/qld_leaderboard.png
```

![LDS leaderboard](figures/lds_leaderboard.png)

![QLD leaderboard](figures/qld_leaderboard.png)
