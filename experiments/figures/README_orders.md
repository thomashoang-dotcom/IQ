## Rental order figure

Run the following commands inside the figures directory. Python 3.12.16 and Matplotlib 3.10.8 were used for the included rendering. The script uses the bundled DejaVu Sans font. The only data inputs are the neighboring orders/measured/cases.csv and orders/measured/summary.csv files.

```sh
python -B make_orders.py
pdfinfo orders.pdf
pdftotext -layout orders.pdf -
```

The first command recreates the 7 × 2 inch vector PDF and 300 dpi PNG. The last two optional commands use Poppler to check dimensions and text extraction. Labels are 9 pt at the original size. Each point is an arithmetic mean over the same 54 histories, dividing the retained count in each by its original catalog size. The black point at zero attempts is the common range screen. Low first and high first refer to increasing and decreasing mean normalized benefit. For time checkpoints, progress stops at the last completed attempt before or at the cutoff, with a maximum of 36 attempts. The representative prefix is the middle of three trials ranked by completed attempts. The lines connect measurements to aid comparison.
