# lasersustainable — IoU-based geometric conformity of laser-cut parts

Code, data and results for the paper

> S. Asmal, A. Mapparaga and F. N. Jannah, "Computer Vision-Based Evaluation of Geometric Conformity in Acrylic Laser Cutting Using Intersection over Union Analysis," *Journal of Engineering Management and Systems Engineering* (under review, manuscript JEMSE-12566).

The program measures how closely a laser-cut part follows its design contour from **one top-view photograph** and the **design file**. No measuring instrument is needed: the design file serves as both the reference shape and the length scale.

![Workflow](figures/Fig1_workflow.png)

## What it computes

For every specimen photograph:

| Output | Meaning |
|---|---|
| `IoU` | Intersection over Union between the registered design mask *A* and the part mask *B*, \|A ∩ B\| / \|A ∪ B\| |
| `Dice` | 2\|A ∩ B\| / (\|A\| + \|B\|) |
| `area_ratio` | part area / design area |
| `missing_mm2`, `excess_mm2` | area in the design but not in the part, and vice versa (mm²) |
| `dev_mean_mm`, `dev_abs_mean_mm`, `dev_p95_mm` | signed distance of the part edge from the design contour: mean, mean absolute, 95th percentile of absolute value (mm; negative = inside the design) |
| `IoU_own_scale`, `IoU_shape` | sensitivity variants: IoU at the photo's own fitted scale, and scale-free IoU |
| `align_deg`, `reflection_mm2` | straightening angle applied, and area recovered by reflection removal |

## Method in brief

1. **Design reference.** The closed cutting path is read from the SVG file (millimetre units) and stored as a signed distance field (80 px/mm).
2. **Straightening.** The part's rotation relative to the design is estimated by a coarse registration and the photograph is rotated about the part centroid (bicubic).
3. **Segmentation.** Grayscale → 5 × 5 Gaussian blur → Otsu threshold → **reflection removal** → largest outer contour, filled.
   Specular reflections on the glossy cut edge are bright, so Otsu would count them as missing material. Their colour is the same as the edge shadow, so a geometric criterion is used: the bright mask is opened with a disc of radius 0.10 mm; bright regions that are then cut off from the image border lie inside the dark rim of the part and are reassigned to it. The design mask itself is unchanged by this step for radii up to 1.0 mm.
4. **Scale calibration without physical measurement.** For each photograph a similarity transform and a uniform inward edge offset (the kerf) are fitted jointly; with a fixed camera, the median of the fitted scales is the common scale *S*.
5. **Registration.** Rigid (translation + rotation) registration at *S* maximising IoU, coarse-to-fine (rotation grid → Powell at 1/4 resolution → Nelder–Mead at full resolution).
6. **Metrics** as listed above, plus mask and overlay images for inspection.

## Validation on synthetic images

`tests/test_synthetic.py` renders the design at known scales (33 and 38 px/mm), rotations (−4.5° to 3.5°) and uniform inward offsets (0–0.18 mm), adds blur and noise, and runs the full pipeline:

| S (px/mm) | rotation (°) | offset (mm) | fitted S | fitted offset | IoU | true IoU |
|---:|---:|---:|---:|---:|---:|---:|
| 38.0 | 0.0 | 0.00 | 38.000 | 0.000 | 0.9993 | 1.0000 |
| 38.0 | 3.5 | 0.06 | 38.000 | 0.060 | 0.9826 | 0.9827 |
| 38.0 | −4.5 | 0.12 | 38.000 | 0.120 | 0.9663 | 0.9663 |
| 38.0 | 2.0 | 0.18 | 38.002 | 0.180 | 0.9504 | 0.9504 |
| 33.0 | −2.0 | 0.10 | 33.000 | 0.100 | 0.9716 | 0.9717 |

Scale and offset are recovered to within 0.01 % and 0.001 mm, and IoU to within 0.001. Synthetic images do not contain perspective, lens distortion or lighting effects; these are discussed in the paper (Section 4.3).

## Main results (28 specimens, 2 mm black PMMA, 30 W CO₂ laser)

* IoU ranged from **0.9490** (80 % power, 10 mm/s) to **0.9803** (10 % power, 100 mm/s).
* IoU decreased with laser power (Spearman ρ = −0.884, p < 0.001; one-way ANOVA F(4, 23) = 17.59, η² = 0.754) and, at fixed power, increased with cutting speed (OLS β = 3.35 × 10⁻⁵ per mm/s, p < 0.001; R² = 0.843).
* The cut edge lay 0.05–0.18 mm inside the design contour; IoU is almost linear in the mean edge deviation (r = 0.998; 0.01 IoU ≈ 0.04 mm).
* Common image scale 38.09 px/mm (coefficient of variation of the per-photo fitted scales 0.18 %).

![Heatmap](figures/Fig3_heatmap.png)

## Repository layout

```
laser_iou.py            main pipeline (reference, straightening, segmentation, calibration, registration, metrics)
analyze.py              statistics: Spearman, ANOVA (+ Levene, Kruskal–Wallis), OLS with HC3, VIF, residual tests, sensitivity models
sensitivity.py          ±0.5 % image-scale sensitivity
compare_repeat.py       second-session reproducibility check (4 specimens)
make_figures.py         all paper figures and the graphical abstract (Arial; PNG 600 dpi + SVG)
reflection_figure.py    before/after illustration of reflection removal
tests/                  synthetic validation test
conditions.csv          photo file → laser power (%), cutting speed (mm/s), housing temperature (°C)
conditions_repeat.csv   the same for the second-session photographs
reference/              design file (SVG, millimetres)
photos/                 28 specimen photographs (main session)
photos_repeat/          4 photographs of the 80 % power specimens (second session)
results/                iou_results.csv, statistics.json, calibration.json, sensitivity_scale.json,
                        aligned/ (straightened photos), masks/ (part, reflection, registration), overlays/
results_repeat/         results for photos_repeat/
figures/                paper figures (PNG + SVG)
```

## Reproducing the results

Python ≥ 3.10. The results in `results/` and the figures in the article were produced with **Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, OpenCV 5.0.0 (opencv-python 5.0.0.93) and Matplotlib 3.11.2**. To reproduce them exactly, install the pinned versions with `pip install -r requirements-lock.txt`; `requirements.txt` gives the minimum versions the code is expected to work with.

Version 1.1 (see `CITATION.cff`) corresponds to the results reported in the article (JEMSE-12566, minor revision); the exact commit is given in the article's Data Availability statement.

```bash
pip install -r requirements.txt
python laser_iou.py                       # ~7 min for 28 photos; writes results/
python laser_iou.py --photos photos_repeat --conditions conditions_repeat.csv --out results_repeat
python analyze.py                         # results/statistics.json
python sensitivity.py                     # results/sensitivity_scale.json
python compare_repeat.py
python make_figures.py                    # figures/ (uses Arial: set ARIAL_DIR to a folder with Arial*.ttf if needed)
python -m pytest tests -q                 # synthetic validation (~1 min)
```

Your own parts: put the photographs in a folder, list them in a CSV with the columns `file,power_pct,speed_mm_s,housing_temp_C`, and run

```bash
python laser_iou.py --photos MY_PHOTOS --conditions MY_CONDITIONS.csv --svg MY_DESIGN.svg --out MY_RESULTS
```

Options: `--scale` fixes the image scale (px/mm) instead of self-calibrating (e.g. when a scale bar is used); `--reflection-r` sets the reflection-removal radius in mm (0 disables it).

**Imaging requirements.** Dark part on a light, uniform background; camera fixed perpendicular to the background for the whole series; the design SVG must contain a single closed path in millimetre units.

## Limitations

IoU here is a relative conformity indicator for parts imaged with the same set-up, not a dimensional tolerance. Absolute values depend on the calibrated scale; comparisons between conditions are more reliable than absolute values. See Section 4.3 of the paper.

## Citation

See `CITATION.cff`. Please cite the paper once published.

## License

Code: MIT License (`LICENSE`). Photographs, design file, results and figures: CC BY 4.0 (`LICENSE-DATA`).
