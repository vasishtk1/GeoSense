# Distillation (Phase 3)

An attempt to make the browser model smarter without making it bigger, by letting it learn from a much larger teacher model. The first run did not beat the baseline, so the site still uses the baseline model.

## How it works

1. **Teacher.** CLIP (OpenAI's ViT-L/14, about 75 times bigger than the browser model) describes every photo once (`training/teacher_embed.py`). A small network learns to turn those descriptions into geocell guesses (`training/teacher_head.py`).
2. **Labels.** The teacher writes down its top 32 guesses for every training photo. Each photo is labeled by a copy of the teacher trained on the other 4 fifths of the photos (out-of-fold labels), so the teacher never just repeats an answer it memorized. Out-of-fold top-1 (35.4%) matched validation (35.4%), so the labels are honest.
3. **Student.** The same MobileNetV3, trained the same way as the baseline, except each target is 70% teacher guesses and 30% true location (`training/distill.py`).

Notebooks: `02_teacher.ipynb` (about 1 hour on a T4), then `03_distill.ipynb` (about 1.5 hours).

## Results

50,000 test photos, December 2026:

| | Baseline | Distilled | Teacher (CLIP) |
|---|---|---|---|
| Within 25 km | 1.5% | 1.3% | 1.9% |
| Within 200 km | 19.8% | 17.9% | 25.2% |
| Within 750 km | 40.2% | 40.0% | 56.5% |
| Within 2500 km | 61.8% | 64.0% | 80.2% |
| Right country | 42.9% | 43.1% | 58.3% |
| Right cell | 19.6% | 17.3% | 26.6% |
| Median error | 1,300 km | 1,252 km | 573 km |
| Size | 8 MB | 8 MB | about 600 MB |

The student got slightly better at the coarse guess and slightly worse at the precise one. Likely reasons:

- **The teacher's guesses are spread out.** CLIP is much better at the continent and country than at the exact cell, and with 70% weight the student learned to spread its bets too.
- **Too short.** Distillation usually needs many more epochs than normal training. The student used the baseline's 8 and was still improving.
- **Different views.** The teacher labeled the centered square of each photo, while the student trained on random crops.

## Next try

A lower teacher weight (30%) and a longer run. `python -m training.train --run distilled --teacher --teacher-weight 0.3 --finetune-epochs 12`.
