NVCC := /usr/local/cuda/bin/nvcc
CXX  := /usr/bin/g++-15
CXXFLAGS := -O3 -arch=sm_86 -ccbin $(CXX) --allow-unsupported-compiler -Xcompiler "-fopenmp -O3 -march=native"

all: flint_qwen35 image_engine/qwen21_enc_daemon image_engine/libqwen21_dit_cuda.so

flint_qwen35: src/flint_qwen35.cu include/quants.cuh include/gguf.hpp include/qwen3_tokenizer.hpp include/qwen3vl_vision.cuh include/server.hpp
	$(NVCC) $(CXXFLAGS) -Iinclude src/flint_qwen35.cu -lcublas -o flint_qwen35

image_engine/qwen21_enc_daemon: image_engine/csrc/qwen21_enc_daemon.cu image_engine/csrc/gguf.hpp image_engine/csrc/quants.cuh image_engine/csrc/qwen3_tokenizer.hpp image_engine/csrc/qwen3vl_vision.cuh
	$(NVCC) $(CXXFLAGS) -Iimage_engine/csrc image_engine/csrc/qwen21_enc_daemon.cu -lcublas -o image_engine/qwen21_enc_daemon

image_engine/libqwen21_dit_cuda.so: image_engine/csrc/qwen21_dit_cuda.cu image_engine/csrc/gguf.hpp image_engine/csrc/quants.cuh
	$(NVCC) -O3 -arch=sm_86 -ccbin $(CXX) --allow-unsupported-compiler -Iimage_engine/csrc --shared -Xcompiler "-fPIC -fopenmp -O3 -march=native" image_engine/csrc/qwen21_dit_cuda.cu -lcublas -o image_engine/libqwen21_dit_cuda.so

clean:
	rm -f flint_qwen35 image_engine/qwen21_enc_daemon image_engine/libqwen21_dit_cuda.so
