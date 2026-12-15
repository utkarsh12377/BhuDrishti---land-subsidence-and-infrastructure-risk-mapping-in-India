# Paper draft

`bhudrishti.tex` is a 4-page IEEE conference-format draft; `refs.bib` holds the references (every
DOI was checked to resolve on 18 Dec 2026).

* Compile on Overleaf (upload both files) or locally with `latexmk -pdf bhudrishti.tex`. It has not
  been compiled in this repository yet, because no TeX installation was available.
* Every number that depends on real radar data is written as `\pending{...}` and prints in red.
  Replace each one only with a number produced by the pipeline (`results/`), never by hand.
* Simulated results are labelled as simulated in the text and table captions.
