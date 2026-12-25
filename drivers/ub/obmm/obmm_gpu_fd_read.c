/*
 * Read a local OBMM export device and check the GPU test pattern.
 * Run this on the exporter, for example:
 *   ./obmm_gpu_fd_read 1
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_fd_read obmm_gpu_fd_read.c
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#define GPU_TEST_MAGIC 0x4750554d454d3031ULL

#define OBMM_SHM_MEM_NORMAL 0x1
#define OBMM_SHM_MEM_READWRITE 0x8
#define OBMM_SHM_CACHE_INVAL 0x1

struct obmm_cmd_update_range {
	unsigned long long start;
	unsigned long long end;
	unsigned char mem_state;
	unsigned char cache_ops;
} __attribute__((aligned(8)));

#define OBMM_SHMDEV_UPDATE_RANGE _IOW('X', 0, struct obmm_cmd_update_range)

static int read_region_size(int mem_id, size_t *size)
{
	char path[128];
	FILE *fp;
	unsigned long long value;
	const char *candidates[] = {
		"/sys/devices/obmm/obmm_shmdev%d/size",
		"/sys/devices/virtual/obmm/obmm_shmdev%d/size",
	};
	size_t i;

	for (i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
		snprintf(path, sizeof(path), candidates[i], mem_id);
		fp = fopen(path, "r");
		if (!fp)
			continue;
		if (fscanf(fp, "%llx", &value) == 1) {
			fclose(fp);
			*size = (size_t)value;
			return 0;
		}
		fclose(fp);
	}

	fprintf(stderr, "cannot read size of obmm_shmdev%d\n", mem_id);
	return -1;
}

int main(int argc, char **argv)
{
	int mem_id = 1;
	int fd;
	int cacheable = 0;
	size_t size = 0;
	unsigned long long *buf;
	size_t words;
	size_t i;
	size_t bad = 0;
	char path[64];

	if (argc > 1)
		mem_id = atoi(argv[1]);
	if (read_region_size(mem_id, &size) != 0)
		return 1;

	snprintf(path, sizeof(path), "/dev/obmm_shmdev%d", mem_id);
	fd = open(path, O_RDWR | O_SYNC);
	if (fd < 0 && errno == EPERM) {
		printf("%s rejected O_SYNC, falling back to cacheable mapping\n", path);
		fd = open(path, O_RDWR);
		cacheable = 1;
	}
	if (fd < 0) {
		perror(path);
		return 1;
	}

	if (cacheable) {
		struct obmm_cmd_update_range range;

		buf = mmap(NULL, size, PROT_NONE, MAP_SHARED, fd, 0);
		if (buf == MAP_FAILED) {
			perror("mmap");
			return 1;
		}
		range.start = (unsigned long long)(uintptr_t)buf;
		range.end = range.start + size;
		range.mem_state = OBMM_SHM_MEM_NORMAL | OBMM_SHM_MEM_READWRITE;
		range.cache_ops = OBMM_SHM_CACHE_INVAL;
		if (ioctl(fd, OBMM_SHMDEV_UPDATE_RANGE, &range) != 0) {
			perror("set cacheable readwrite");
			return 1;
		}
		printf("mapped %s size=0x%zx cacheable\n", path, size);
	} else {
		buf = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (buf == MAP_FAILED) {
			perror("mmap");
			return 1;
		}
		printf("mapped %s size=0x%zx with O_SYNC\n", path, size);
	}

	words = size / sizeof(*buf);
	printf("first words:");
	for (i = 0; i < 4 && i < words; i++)
		printf(" [%zu]=0x%llx", i, buf[i]);
	printf("\n");

	for (i = 0; i < words; i++) {
		unsigned long long expect = GPU_TEST_MAGIC ^ (unsigned long long)i;

		if (buf[i] != expect) {
			if (bad < 4)
				printf("mismatch at word %zu: got 0x%llx expect 0x%llx\n",
				       i, buf[i], expect);
			bad++;
		}
	}

	if (bad == 0) {
		printf("export mapping matches the node1 write pattern\n");
	} else {
		size_t zeros = 0;

		for (i = 0; i < words; i++) {
			if (buf[i] == 0)
				zeros++;
		}
		if (zeros == words)
			printf("export mapping is all zeros\n");
		else
			printf("export mapping mismatch: %zu of %zu words differ, %zu words are zero\n",
			       bad, words, zeros);
	}

	munmap(buf, size);
	close(fd);
	return bad == 0 ? 0 : 2;
}
