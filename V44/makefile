MAIN = V44
PLOT_DIR = plots

PLOTS = \
	$(PLOT_DIR)/detektorscan.pdf \
	$(PLOT_DIR)/z_scan.pdf \
	$(PLOT_DIR)/rockingscan.pdf \
	$(PLOT_DIR)/reflektivitaet_geometrie.pdf \
	$(PLOT_DIR)/reflektivitaet_roh_diff.pdf \
	$(PLOT_DIR)/reflektivitaet_fresnel.pdf \
	$(PLOT_DIR)/kiessig_minima.pdf \
	$(PLOT_DIR)/parratt_fit.pdf \
	$(PLOT_DIR)/parratt_sensitivitaet.pdf

PYTHON = MPLBACKEND=Agg python3

.PHONY: all plots clean

BILDER = $(wildcard bilder/*.png)

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex $(PLOTS) $(BILDER)
	lualatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	lualatex -interaction=nonstopmode -halt-on-error $(MAIN).tex

plots: $(PLOTS)

$(PLOT_DIR)/detektorscan.pdf: aufgabe_a.py | $(PLOT_DIR)
	$(PYTHON) $<

$(PLOT_DIR)/z_scan.pdf $(PLOT_DIR)/rockingscan.pdf $(PLOT_DIR)/reflektivitaet_geometrie.pdf: aufgabe_b.py | $(PLOT_DIR)
	$(PYTHON) $<

$(PLOT_DIR)/reflektivitaet_roh_diff.pdf $(PLOT_DIR)/reflektivitaet_fresnel.pdf: aufgabe_c.py | $(PLOT_DIR)
	$(PYTHON) $<

$(PLOT_DIR)/kiessig_minima.pdf: aufgabe_d.py | $(PLOT_DIR)
	$(PYTHON) $<

$(PLOT_DIR)/parratt_fit.pdf $(PLOT_DIR)/parratt_sensitivitaet.pdf: aufgabe_g.py | $(PLOT_DIR)
	$(PYTHON) $<

$(PLOT_DIR):
	mkdir -p $@

clean:
	rm -f $(MAIN).aux $(MAIN).log $(MAIN).toc $(MAIN).out $(MAIN).bbl $(MAIN).blg $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz