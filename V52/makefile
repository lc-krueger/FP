.PHONY: all clean

BILDER = $(wildcard bilder/*.png bilder/*.jpg bilder/*.JPG)
SKRIPTE = R_vs_f.py L_vs_f.py C_vs_f.py l_alpha.py

all: V52.pdf

.plots: $(SKRIPTE)
	python R_vs_f.py
	python L_vs_f.py
	python C_vs_f.py
	python l_alpha.py
	touch .plots

V52.pdf: V52.tex header.tex .plots $(BILDER)
	lualatex V52.tex
	lualatex V52.tex

clean:
	rm -f .plots *.aux *.log *.out *.toc *.xml *.bcf *.blg *.bbl *.run.xml *.fls *.fdb_latexmk