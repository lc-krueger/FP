.PHONY: all clean

all: V52.pdf


V60.pdf: V52.tex bilder/oszill.jpg
	lualatex V52.tex
	lualatex V52.tex

clean:
	rm -f *.aux *.log *.out *.toc *.xml *.bcf *.blg *.bbl *.run.xml *.fls *.fdb_latexmk