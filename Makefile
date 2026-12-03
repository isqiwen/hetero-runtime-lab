PRESET ?= cuda-release
BUILD_DIR := build/$(PRESET)

.PHONY: help build test asan demo bench foundations clean-outputs clean-build

help:
	@echo "hetero-runtime-lab shortcuts (override preset with PRESET=release|debug|asan|cuda-release)"
	@echo "  make build          Configure and build ($(PRESET))"
	@echo "  make test           Build and run CTest suite ($(PRESET))"
	@echo "  make asan           Build and run tests under ASan + UBSan"
	@echo "  make demo           Run hrl_cli cross-backend demo + trace summary -> outputs/"
	@echo "  make bench          Run LLM GEMM benchmark + SimNPU Roofline plot -> outputs/"
	@echo "  make foundations    Run hardware foundation micro-benchmarks (FalseSharing/Cache/FP/CUDA)"
	@echo "  make clean-outputs  Remove generated artifacts in outputs/ (keeps folder skeleton)"
	@echo "  make clean-build    Remove build/ directory"

build:
	cmake --preset $(PRESET)
	cmake --build --preset $(PRESET)

test: build
	ctest --preset $(PRESET) --output-on-failure

asan:
	cmake --preset asan
	cmake --build --preset asan
	ctest --preset asan --output-on-failure

demo: build
	./$(BUILD_DIR)/hrl_cli --m 256 --n 256 --k 256 --cmd-dump
	python3 tools/inspect_trace.py

bench: build
	./$(BUILD_DIR)/benchmarks/bench_gemm
	python3 tools/plot_roofline.py --device SimNPU

foundations: build
	./$(BUILD_DIR)/benchmarks/bench_foundations

clean-outputs:
	find outputs -type f ! -name 'README.md' ! -name '.gitkeep' -delete
	@echo "Cleaned outputs/ (directory skeleton preserved)."

clean-build:
	rm -rf build
