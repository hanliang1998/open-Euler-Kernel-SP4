/*
 * Write a known pattern into a borrowed NUMA node.
 * For the GPU export test, run this on the importer after
 *   ubsectl create memory -t numa -s 128M -n gpu_test
 * and pass the printed numa-id.
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_numa_write obmm_gpu_numa_write.c
 *
 * Run:
 *   ./obmm_gpu_numa_write 5 128M
 */

#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>

#define GPU_TEST_MAGIC 0x4750554d454d3031ULL
#define MPOL_BIND 2

static size_t parse_size(const char *text)
{
	char *end = NULL;
	unsigned long long size = strtoull(text, &end, 0);

	if (end && (*end == 'K' || *end == 'k'))
		size *= 1024ULL;
	else if (end && (*end == 'M' || *end == 'm'))
		size *= 1024ULL * 1024ULL;
	else if (end && (*end == 'G' || *end == 'g'))
		size *= 1024ULL * 1024ULL * 1024ULL;
	else if (end && *end != '\0') {
		fprintf(stderr, "invalid size: %s\n", text);
		exit(1);
	}
	return (size_t)size;
}

static void flush_range(void *addr, size_t len)
{
	uintptr_t start = (uintptr_t)addr & ~63UL;
	uintptr_t end = ((uintptr_t)addr + len + 63UL) & ~63UL;
	uintptr_t p;

	for (p = start; p < end; p += 64)
		__asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
	__asm__ volatile("dsb sy" ::: "memory");
}

int main(int argc, char **argv)
{
	int numa_id = 5;
	size_t size = 128UL * 1024UL * 1024UL;
	unsigned long nodemask;
	unsigned long long *buf;
	size_t words;
	size_t i;
	long rc;

	if (argc > 1)
		numa_id = atoi(argv[1]);
	if (argc > 2)
		size = parse_size(argv[2]);
	if (numa_id < 0 || numa_id >= (int)(8 * sizeof(nodemask))) {
		fprintf(stderr, "numa id out of range\n");
		return 1;
	}
	if (size < sizeof(*buf) || (size % sizeof(*buf)) != 0) {
		fprintf(stderr, "size must be a non-zero multiple of 8\n");
		return 1;
	}

	buf = mmap(NULL, size, PROT_READ | PROT_WRITE,
		   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (buf == MAP_FAILED) {
		perror("mmap");
		return 1;
	}

	nodemask = 1UL << numa_id;
	rc = syscall(SYS_mbind, buf, size, MPOL_BIND, &nodemask,
		     8 * sizeof(nodemask), 0);
	if (rc != 0) {
		perror("mbind");
		munmap(buf, size);
		return 1;
	}

	words = size / sizeof(*buf);
	for (i = 0; i < words; i++)
		buf[i] = GPU_TEST_MAGIC ^ (unsigned long long)i;

	flush_range(buf, size);

	printf("wrote %zu bytes to numa node %d\n", size, numa_id);
	printf("pattern magic=0x%llx first=0x%llx last=0x%llx\n",
	       GPU_TEST_MAGIC, buf[0], buf[words - 1]);
	printf("keep this process running, then read the GPU buffer on the exporter\n");
	printf("press Enter to release the mapping and exit\n");
	fflush(stdout);
	getchar();

	munmap(buf, size);
	return 0;
}
