HUGO ?= hugo
PYTHON ?= python3

.PHONY: all build check serve clean

all: build check

build:
	$(HUGO) --gc --minify --cleanDestinationDir

check:
	$(PYTHON) tools/check_site.py

serve:
	$(HUGO) server --renderToMemory

clean:
	rm -rf docs
