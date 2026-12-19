PDFLATEX := $(shell command -v pdflatex || echo /Library/TeX/texbin/pdflatex)
BIBTEX   := $(shell command -v bibtex || echo /Library/TeX/texbin/bibtex)

TARGET   := main

.PHONY: all pdf sync clean distclean check

all: pdf sync

pdf: $(TARGET).pdf

sync: $(TARGET).pdf
	cp $(TARGET).pdf ../website/backloop_paper.pdf

$(TARGET).pdf: $(TARGET).tex references.bib figures/fig1_mechanism.pdf figures/fig2_benchmarks.pdf figures/fig3_generalization.pdf
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	@if [ -f references.bib ]; then $(BIBTEX) $(TARGET); fi
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)

check: $(TARGET).pdf
	@echo "=== Checking for undefined references or citations ==="
	@! grep -E "LaTeX Warning: (Reference|Citation).*undefined" $(TARGET).log

clean:
	rm -f $(TARGET).aux $(TARGET).bbl $(TARGET).blg $(TARGET).log $(TARGET).out $(TARGET).toc $(TARGET).fls $(TARGET).fdb_latexmk

distclean: clean
	rm -f $(TARGET).pdf
