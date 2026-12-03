"""Copy the notebook script up to cell 24 (upload / train / launch) into nil_app.py."""
import sys
src = open(sys.argv[1], encoding="utf-8").read()
cut = src.index("# %% [markdown]\n# ## 24.")
open(sys.argv[2], "w", encoding="utf-8").write(src[:cut])
