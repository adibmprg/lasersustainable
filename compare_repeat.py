#!/usr/bin/env python3
"""Reproducibility check: compare the scale-free IoU of the four specimens photographed again in a
second session (results_repeat/) with the same specimens in the main session (results/)."""
import csv

def load(path):
    return {(r['power_pct'], r['speed_mm_s']): float(r['IoU_shape']) for r in csv.DictReader(open(path))}

main, rep = load('results/iou_results.csv'), load('results_repeat/iou_results.csv')
print(f"{'power %':>8} {'speed mm/s':>11} {'main':>8} {'repeat':>8} {'diff':>8}")
for k in sorted(rep, key=lambda k: float(k[1])):
    print(f"{k[0]:>8} {k[1]:>11} {main[k]:8.4f} {rep[k]:8.4f} {main[k] - rep[k]:+8.4f}")
