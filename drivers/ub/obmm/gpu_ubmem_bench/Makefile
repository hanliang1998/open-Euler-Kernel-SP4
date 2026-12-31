CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra

.PHONY: all clean

all: gpu_ubmem_bench

gpu_ubmem_bench: gpu_ubmem_bench.c
	$(CC) $(CFLAGS) -o $@ $< -ldl

clean:
	rm -f gpu_ubmem_bench
