# Local wave speed and the arterial pressure law

Code for A. Arderiu, "Can Local Wave Speed Identify the Arterial Pressure Law in Calibration-Free
Blood Pressure Estimation?" It reproduces every figure and every computed number in the paper.

```sh
pip install -r requirements.txt
python figures.py        # Figs. 1-3 -> figures/*.pdf, figures/numbers.json
python text_numbers.py   # numbers in the text and Table I
python sheep.py          # sheep artery results
```

Each script runs in a few seconds.

| File | Contents |
| --- | --- |
| `model.py` | The two exponential laws, their wave speeds, the two-speed inversion, the separation tolerance and the compatible pressure sets |
| `sheep.py` | Loading and processing of the sheep carotid data, and the sheep results |
| `figures.py` | Figs. 1-3 |
| `text_numbers.py` | Constructed profiles, three-speed counterexample, separation bounds, random errors, laws outside the exponential family, published group averages |
| `data/sheep/` | Subset of the extension-inflation data of Vervenne et al. ([doi:10.48804/3SI2PR](https://doi.org/10.48804/3SI2PR)), MIT License; see its README |

Values read from published papers (group means, plotted curves) are entered in `text_numbers.py`
next to the calculation that uses them, with their source.

## License

MIT, see `LICENSE`. The sheep data keep their own MIT License and copyright notice in `data/sheep/README.md`.
