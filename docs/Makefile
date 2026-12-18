PANDOC ?= pandoc
PDF_ENGINE ?= pdflatex
NPX ?= npx

SOURCE := architecture.md
MERMAID_FILTER := mermaid.lua
PUPPETEER_CONFIG := puppeteer.json
BUILD_DIR := .build
PDF := architecture.pdf

.PHONY: all pdf clean check-tools

all: pdf

pdf: $(PDF)

$(PDF): $(SOURCE) $(MERMAID_FILTER) $(PUPPETEER_CONFIG) | check-tools
	mkdir -p $(BUILD_DIR)
	$(PANDOC) $(SOURCE) --from=gfm --standalone \
		--lua-filter=$(MERMAID_FILTER) --pdf-engine=$(PDF_ENGINE) \
		--variable=graphics --metadata title="GLLM model architecture" \
		--output=$(PDF)

check-tools:
	@command -v $(PANDOC) >/dev/null 2>&1 || { \
		echo "error: pandoc is required to build $(PDF)" >&2; \
		exit 1; \
	}
	@command -v $(PDF_ENGINE) >/dev/null 2>&1 || { \
		echo "error: $(PDF_ENGINE) is required to build $(PDF)" >&2; \
		exit 1; \
	}
	@command -v $(NPX) >/dev/null 2>&1 || { \
		echo "error: $(NPX) is required to render Mermaid diagrams" >&2; \
		exit 1; \
	}
	@kpsewhich xcolor.sty >/dev/null 2>&1 && \
		kpsewhich cmr10.pfb >/dev/null 2>&1 || { \
		echo "error: the TeX installation is incomplete" >&2; \
		echo "install texlive-latex-recommended and texlive-fonts-recommended" >&2; \
		exit 1; \
	}

clean:
	rm -rf $(BUILD_DIR)
	rm -f $(PDF)
