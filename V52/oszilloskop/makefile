.PHONY: all clean

all: V52.pdf

1PD_spektrum.pdf: aufgabe4.py
	python3 aufgabe4.py

1PD_spektrum_ch1_ch2.pdf: aufgabe4.2.py
	python3 aufgabe4.2.py

2PD_spektrum_fit.pdf: aufgabe5.py
	python3 aufgabe5.py

V60.pdf: V52.tex bilder/oszill.jpg
	lualatex V52.tex
	lualatex V52.tex

clean:
	rm -f *.aux *.log *.out *.toc *.xml *.bcf *.blg *.bbl *.run.xml *.fls *.fdb_latexmk