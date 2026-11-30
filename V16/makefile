.PHONY: all clean

PLOTS = strahlungsprofil.png \
        druck_spannung_mit_ohne_folie.png \
        wirkungsquerschnitt_rutherford.png

BILDER = bilder/Fig.2.4.png \
         bilder/Fig.6.3.png \
         bilder/Thermschema.png \
         bilder/Aufbau_foto.jpg \
         bilder/Abmessungen.png \
         bilder/Drehschieberpumpe.png \
         bilder/Scrollpumpe.png \
         images/unverstaerkt.jpg \
         images/verstaerkt.jpg

all: V16_korrektur.pdf

$(PLOTS): auswertung_korr.py
	python3 auswertung_korr.py

V16_korrektur.pdf: V16_korrektur.tex header.tex $(BILDER) $(PLOTS)
	lualatex V16_korrektur.tex
	lualatex V16_korrektur.tex

clean:
	rm -f *.aux *.log *.out *.pdf *.toc *.xml *.bcf *.blg *.bbl *.run.xml *.fls *.fdb_latexmk $(PLOTS)