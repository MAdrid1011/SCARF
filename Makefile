PYTHON ?= .venv/bin/python

.PHONY: build test bench bench-full synth fpga plot clean

build:
	$(PYTHON) scarf.py build

test:
	$(PYTHON) scarf.py test

bench:
	$(PYTHON) scarf.py benchmark

bench-full:
	$(PYTHON) scarf.py benchmark --sensitivity

synth:
	$(PYTHON) scarf.py synth --mhz 1000 --jobs 8 --cores 4

fpga:
	$(PYTHON) scarf.py fpga

plot:
	$(PYTHON) scarf.py plot

clean:
	rm -rf sim/build chisel/generated* results/gauss_dumps
