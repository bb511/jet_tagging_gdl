# Notebooks

The scripts here make the paper's figures and tables.
The tables and Figs 3 and 4 are made from the released results in `inputs/results/`, which `inputs/results/INDEX.md` describes.
Figs 1 and 2 are made from one jet of the hls4ml test split, in `inputs/fig1/jet212656/`.
The Wolfram scripts were run with Wolfram 14.1.
Run the commands from the repository root.

## Tables

```bash
wolframscript -f notebooks/tables/make_tables.wls notebooks/inputs/results <out dir>
```

writes the tabular of every table of the paper but Tabs 14 and 18, which the paper's source holds.
`<out dir>` must exist.
The files are:

| Table   | File                                                                                           |
| ------- | ---------------------------------------------------------------------------------------------- |
| 1       | `embedded.tex`                                                                                 |
| 2       | `moments.tex`                                                                                  |
| 3       | `fpga.tex`                                                                                     |
| 4       | `clean.tex`                                                                                    |
| 5       | `grid_accuracy.tex`                                                                            |
| 6, 7, 8 | `grid_probes_px_py_pz_e.tex`, `grid_probes_pt_eta_phi.tex`, `grid_probes_pt_etarel_phirel.tex` |
| 9       | `embedded_probes.tex`                                                                          |
| 10      | `top_calibration.tex`                                                                          |
| 11      | `top_grid.tex`                                                                                 |
| 12      | `top_fpga.tex`                                                                                 |
| 13      | `costs.tex`                                                                                    |
| 15      | `fpga_repro.tex`                                                                               |
| 16      | `fpga_designs.tex`                                                                             |
| 17      | `fpga_ablation.tex`                                                                            |

## Figures 3 and 4

Open `section5.nb` in Mathematica and evaluate it (Evaluation > Evaluate Notebook).
It reads `inputs/results/` and writes `section5/fig3_regimes.pdf` and `section5/fig4_cost.pdf`, with PNG copies, at their printed size.
It also shows the summaries that Sec. 5 reads: the regimes, the coordinates, the twins of Sec. 5.1 and the ceiling of Sec. 5.4.
The figures use the font TeX Gyre Termes, which must be installed.
The code of both figures and the house style are in `lib/`.
The counts and ranges that Secs 5.2 and 5.3 quote are printed by

```bash
wolframscript -f notebooks/section5_readings.wls notebooks/inputs/results
```

## Figures 1 and 2

`fig1/export_fig1_jets.py` exports a jet of the test split with its copies under the four groups.
It needs the project's environment, the record (with the variables of `.env` exported) and `PYTHONPATH=.`:

```bash
PYTHONPATH=. python notebooks/fig1/export_fig1_jets.py --cache-dir data/hf \
    --revision fc7104f60a45d528ab597b220d5a7cd8e31cfff8 \
    --test-indices 212656 --iso-axis jet --out notebooks/inputs/fig1/jet212656
```

Without `--test-indices` it exports four candidates per class, which `fig1/contact_sheet.wls` draws side by side for choosing a jet.

The parts of Fig. 1 are the four group panels and the detector cylinder.
`fig1/panels.wls` draws the four group panels, and `fig1/build_cylinder.sh` builds the cylinder with `pdflatex` and `pdftocairo` into `fig1/cms_cylinder_fig1.pdf`:

```bash
wolframscript -f notebooks/fig1/panels.wls notebooks/inputs/fig1/jet212656/fig1_candidates.csv 0 <out stem>
bash notebooks/fig1/build_cylinder.sh "$PWD/notebooks/inputs/fig1/jet212656/fig1_candidates.csv" 0 fig1
```

`fig1/cylinder_template.tex` adapts the CMS coordinate-system figure of Izaak Neutelings (TikZ.net, CC BY-SA 4.0).

The parts of Fig. 2 are the jet before and after a boost along the beam, the softmax charts (their heights are illustrative) and the network glyph:

```bash
wolframscript -f notebooks/fig2/jet_panels.wls notebooks/inputs/fig1/jet212656/fig1_candidates.csv 0 <out dir>
wolframscript -f notebooks/fig2/logits.wls <out dir>
cd notebooks/fig2 && pdflatex -jobname=network_black network.tex \
    && pdflatex -jobname=network_blue "\def\netcolour{0077BB}\input{network.tex}"
```

Figs 1 and 2 were assembled by hand from these parts, and Fig. 5 was drawn by hand.
The released files that no script in the tree writes are listed in the top-level `README.md` (Reproducing the paper).
