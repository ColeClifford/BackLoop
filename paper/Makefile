PDFLATEX := $(shell command -v pdflatex || echo /Library/TeX/texbin/pdflatex)
BIBTEX   := $(shell command -v bibtex || echo /Library/TeX/texbin/bibtex)

TARGET   := main

.PHONY: all pdf clean distclean check

all: pdf

pdf: $(TARGET).pdf

$(TARGET).pdf: $(TARGET).tex references.bib
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	@if [ -f references.bib ]; then $(BIBTEX) $(TARGET) || true; fi
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)

check: $(TARGET).pdf
	@echo "=== Checking for undefined references or citations ==="
	@! grep -E "LaTeX Warning: (Reference|Citation).*undefined" $(TARGET).log

clean:
	rm -f $(TARGET).aux $(TARGET).bbl $(TARGET).blg $(TARGET).log $(TARGET).out $(TARGET).toc $(TARGET).fls $(TARGET).fdb_latexmk

distclean: clean
	rm -f $(TARGET).pdf
