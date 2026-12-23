/*
 * Allocate a 2MB-aligned GPU buffer and keep it alive.
 *
 * Build:
 *   nvcc -o obmm_gpu_alloc obmm_gpu_alloc.cu -lcuda
 *
 * Run, leave this process alive, then paste the printed address and length
 * into obmm_export_gpu.c:
 *   obmm_gpu_export_va
 *   obmm_gpu_export_len
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define ALIGN_2M (2UL * 1024UL * 1024UL)

static void die_cuda(const char *what, cudaError_t err)
{
	fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
	exit(1);
}

static void die_cu(const char *what, CUresult err)
{
	const char *name = "unknown";

	cuGetErrorName(err, &name);
	fprintf(stderr, "%s failed: %s\n", what, name);
	exit(1);
}

int main(int argc, char **argv)
{
	int device = 0;
	size_t size = 128UL * 1024UL * 1024UL;
	size_t alloc_size;
	void *raw = NULL;
	uintptr_t aligned;
	unsigned int sync_memops = 1;
	CUresult cu_ret;
	cudaError_t cuda_ret;

	if (argc > 1)
		device = atoi(argv[1]);
	if (argc > 2)
		size = strtoull(argv[2], NULL, 0);
	if (size == 0 || (size % ALIGN_2M) != 0) {
		fprintf(stderr, "size must be a non-zero multiple of 2MB\n");
		return 1;
	}

	cuda_ret = cudaSetDevice(device);
	if (cuda_ret != cudaSuccess)
		die_cuda("cudaSetDevice", cuda_ret);

	alloc_size = size + ALIGN_2M;
	cuda_ret = cudaMalloc(&raw, alloc_size);
	if (cuda_ret != cudaSuccess)
		die_cuda("cudaMalloc", cuda_ret);

	aligned = ((uintptr_t)raw + ALIGN_2M - 1) & ~(uintptr_t)(ALIGN_2M - 1);
	if (aligned + size > (uintptr_t)raw + alloc_size) {
		fprintf(stderr, "aligned range exceeds the CUDA allocation\n");
		cudaFree(raw);
		return 1;
	}

	cu_ret = cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
				       (CUdeviceptr)aligned);
	if (cu_ret != CUDA_SUCCESS)
		die_cu("cuPointerSetAttribute", cu_ret);

	printf("gpu_device=%d\n", device);
	printf("obmm_gpu_export_va=0x%llx\n", (unsigned long long)aligned);
	printf("obmm_gpu_export_len=0x%llx\n", (unsigned long long)size);
	printf("keep this process running, then export %llu bytes\n",
	       (unsigned long long)size);
	printf("press Enter to free the GPU buffer and exit\n");
	fflush(stdout);
	getchar();

	cudaFree(raw);
	return 0;
}
