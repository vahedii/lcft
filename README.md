# lcft

Numerical code for

**Logarithmic Majorana Interfaces in a Unitary Bulk**
Ali Vahedi and Mehdi Hakami Shalamzari

## Contents

| File | Purpose |
|---|---|
| `verify_size3_lcft.py` | Recomputes every numerical statement of the paper and checks each with an explicit assertion (16 suites). |
| `generate_figures.py` | Regenerates Figs. 1–4 into `figures/`. |

## Usage

```bash
pip install -r requirements.txt
python3 verify_size3_lcft.py           # all suites (a few minutes)
python3 verify_size3_lcft.py 5 7 10    # selected suites
mkdir -p figures && python3 generate_figures.py
```

Suite 5 additionally compares two printed formulas with the paper's LaTeX source when it is available:
`LCFT_TEX=/path/to/paper.tex python3 verify_size3_lcft.py 5`. Without it, that comparison is skipped.

Conventions: t_hop = 0.5, mu = 2 t_hop = 1 (critical), lattice spacing a = 1, v = 2 t_hop a = 1,
g_J = J/(2 t_hop), eta = K/J.

## License

MIT
