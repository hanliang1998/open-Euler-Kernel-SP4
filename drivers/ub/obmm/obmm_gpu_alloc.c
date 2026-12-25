/*
 * Allocate a 2MB-aligned GPU buffer with the CUDA driver library.
 * This does not need nvcc. The NVIDIA driver must already be loaded.
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_alloc obmm_gpu_alloc.c -ldl
 *
 * Run, leave this process alive, then export the printed length.
 * This process pins the buffer itself, because NVIDIA only allows the
 * allocating process to call the persistent P2P API without tokens.
 * CUDA allocations are not zeroed by the driver, so this program clears
 * the buffer before pin and can clear it again with the z command.
 */

#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>

#define OBMM_GPU_PIN_TEST_PIN 1U
#define OBMM_GPU_PIN_TEST_UNPIN 0U

struct obmm_cmd_gpu_pin_test {
	unsigned long long va;
	unsigned long long length;
	unsigned int op;
};

#define OBMM_CMD_GPU_PIN_TEST _IOW('x', 8, struct obmm_cmd_gpu_pin_test)

#define ALIGN_2M (2UL * 1024UL * 1024UL)
#define CU_POINTER_ATTRIBUTE_SYNC_MEMOPS 6

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext;

static void *cuda;
static CUresult (*cuInit)(unsigned int);
static CUresult (*cuDeviceGet)(CUdevice *, int);
static CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*cuCtxSetCurrent)(CUcontext);
static CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*cuMemFree)(CUdeviceptr);
static CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
static CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
static CUresult (*cuCtxSynchronize)(void);
static CUresult (*cuPointerSetAttribute)(const void *, int, CUdeviceptr);
static CUresult (*cuGetErrorName)(CUresult, const char **);

#define GPU_TEST_MAGIC 0x4750554d454d3031ULL

static void die_cu(const char *what, CUresult err)
{
	const char *name = "unknown";

	if (cuGetErrorName)
		cuGetErrorName(err, &name);
	fprintf(stderr, "%s failed: %s (%d)\n", what, name, err);
	exit(1);
}

static void *load_sym(const char *name)
{
	void *sym = dlsym(cuda, name);

	if (!sym) {
		fprintf(stderr, "missing symbol %s in libcuda.so.1\n", name);
		exit(1);
	}
	return sym;
}

static int obmm_fd = -1;

static void obmm_gpu_pin(unsigned long long va, unsigned long long len, unsigned int op)
{
	struct obmm_cmd_gpu_pin_test cmd = {
		.va = va,
		.length = len,
		.op = op,
	};

	if (ioctl(obmm_fd, OBMM_CMD_GPU_PIN_TEST, &cmd) != 0) {
		perror(op == OBMM_GPU_PIN_TEST_PIN ? "pin GPU buffer" : "unpin GPU buffer");
		exit(1);
	}
}

static void load_cuda(void)
{
	cuda = dlopen("libcuda.so.1", RTLD_NOW);
	if (!cuda) {
		fprintf(stderr, "dlopen libcuda.so.1 failed: %s\n", dlerror());
		exit(1);
	}

	cuInit = load_sym("cuInit");
	cuDeviceGet = load_sym("cuDeviceGet");
	cuDevicePrimaryCtxRetain = load_sym("cuDevicePrimaryCtxRetain");
	cuCtxSetCurrent = load_sym("cuCtxSetCurrent");
	cuMemAlloc = load_sym("cuMemAlloc_v2");
	cuMemFree = load_sym("cuMemFree_v2");
	cuMemcpyDtoH = load_sym("cuMemcpyDtoH_v2");
	cuMemsetD8 = load_sym("cuMemsetD8_v2");
	cuCtxSynchronize = load_sym("cuCtxSynchronize");
	cuPointerSetAttribute = load_sym("cuPointerSetAttribute");
	cuGetErrorName = load_sym("cuGetErrorName");
}

static void print_gpu_words(CUdeviceptr va, size_t size, const char *tag)
{
	unsigned long long host[4] = { 0 };
	size_t nbytes = size < sizeof(host) ? size : sizeof(host);
	CUresult ret;

	ret = cuMemcpyDtoH(host, va, nbytes);
	if (ret)
		die_cu("cuMemcpyDtoH", ret);

	printf("%s first words: [0]=0x%llx [1]=0x%llx [2]=0x%llx [3]=0x%llx\n",
	       tag, host[0], host[1], host[2], host[3]);
}

static void zero_gpu_buffer(CUdeviceptr va, size_t size)
{
	CUresult ret;

	ret = cuMemsetD8(va, 0, size);
	if (ret)
		die_cu("cuMemsetD8", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);
}

static void verify_gpu_pattern(CUdeviceptr va, size_t size)
{
	unsigned long long *host;
	size_t words = size / sizeof(*host);
	size_t i;
	size_t bad = 0;
	CUresult ret;

	host = malloc(size);
	if (!host) {
		fprintf(stderr, "malloc host buffer failed\n");
		return;
	}

	ret = cuMemcpyDtoH(host, va, size);
	if (ret) {
		die_cu("cuMemcpyDtoH", ret);
	}

	printf("first words:");
	for (i = 0; i < 4 && i < words; i++)
		printf(" [%zu]=0x%llx", i, host[i]);
	printf("\n");

	for (i = 0; i < words; i++) {
		unsigned long long expect = GPU_TEST_MAGIC ^ (unsigned long long)i;

		if (host[i] != expect) {
			if (bad < 4)
				printf("mismatch at word %zu: got 0x%llx expect 0x%llx\n",
				       i, host[i], expect);
			bad++;
		}
	}

	if (bad == 0)
		printf("GPU buffer matches the node1 write pattern\n");
	else
		printf("GPU buffer mismatch: %zu of %zu words differ\n", bad, words);

	free(host);
}

int main(int argc, char **argv)
{
	int device_index = 0;
	size_t size = 128UL * 1024UL * 1024UL;
	size_t alloc_size;
	CUdevice device;
	CUcontext ctx;
	CUdeviceptr raw = 0;
	CUdeviceptr aligned;
	unsigned int sync_memops = 1;
	CUresult ret;

	if (argc > 1)
		device_index = atoi(argv[1]);
	if (argc > 2) {
		char *end = NULL;

		size = strtoull(argv[2], &end, 0);
		if (end && (*end == 'K' || *end == 'k'))
			size *= 1024UL;
		else if (end && (*end == 'M' || *end == 'm'))
			size *= 1024UL * 1024UL;
		else if (end && (*end == 'G' || *end == 'g'))
			size *= 1024UL * 1024UL * 1024UL;
		else if (end && *end != '\0') {
			fprintf(stderr, "invalid size: %s\n", argv[2]);
			return 1;
		}
	}
	if (size == 0 || (size % ALIGN_2M) != 0) {
		fprintf(stderr, "size must be a non-zero multiple of 2MB\n");
		return 1;
	}

	load_cuda();

	ret = cuInit(0);
	if (ret)
		die_cu("cuInit", ret);
	ret = cuDeviceGet(&device, device_index);
	if (ret)
		die_cu("cuDeviceGet", ret);
	ret = cuDevicePrimaryCtxRetain(&ctx, device);
	if (ret)
		die_cu("cuDevicePrimaryCtxRetain", ret);
	ret = cuCtxSetCurrent(ctx);
	if (ret)
		die_cu("cuCtxSetCurrent", ret);

	alloc_size = size + ALIGN_2M;
	ret = cuMemAlloc(&raw, alloc_size);
	if (ret)
		die_cu("cuMemAlloc", ret);

	aligned = (raw + ALIGN_2M - 1) & ~(CUdeviceptr)(ALIGN_2M - 1);
	if (aligned + size > raw + alloc_size) {
		fprintf(stderr, "aligned range exceeds the CUDA allocation\n");
		cuMemFree(raw);
		return 1;
	}

	ret = cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, aligned);
	if (ret)
		die_cu("cuPointerSetAttribute", ret);

	printf("gpu_device=%d\n", device_index);
	printf("obmm_gpu_export_va=0x%llx\n", (unsigned long long)aligned);
	printf("obmm_gpu_export_len=0x%llx\n", (unsigned long long)size);
	print_gpu_words(aligned, size, "before zero");
	zero_gpu_buffer(aligned, size);
	print_gpu_words(aligned, size, "after zero");

	obmm_fd = open("/dev/obmm", O_RDWR);
	if (obmm_fd < 0) {
		perror("open /dev/obmm");
		cuMemFree(raw);
		return 1;
	}

	obmm_gpu_pin(aligned, size, OBMM_GPU_PIN_TEST_PIN);
	printf("pinned in this process, then export %llu bytes\n",
	       (unsigned long long)size);
	printf("type d to read the GPU buffer, z to zero it, or Enter to exit\n");
	fflush(stdout);

	for (;;) {
		char line[16];

		if (!fgets(line, sizeof(line), stdin))
			break;
		if (line[0] == 'd' || line[0] == 'D') {
			verify_gpu_pattern(aligned, size);
			printf("type d to read, z to zero, or Enter to exit\n");
			fflush(stdout);
			continue;
		}
		if (line[0] == 'z' || line[0] == 'Z') {
			zero_gpu_buffer(aligned, size);
			print_gpu_words(aligned, size, "after zero");
			printf("type d to read, z to zero, or Enter to exit\n");
			fflush(stdout);
			continue;
		}
		break;
	}

	obmm_gpu_pin(aligned, size, OBMM_GPU_PIN_TEST_UNPIN);
	close(obmm_fd);
	cuMemFree(raw);
	return 0;
}
