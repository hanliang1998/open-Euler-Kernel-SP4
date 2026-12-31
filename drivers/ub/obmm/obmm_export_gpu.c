// SPDX-License-Identifier: GPL-2.0+
/*
 * Test path: export a CUDA buffer pinned by obmm_gpu_alloc.
 * The CUDA program must keep that allocation alive until unexport.
 * Pinning must happen in the allocating process. NVIDIA rejects a
 * token-less persistent pin issued from any other process.
 */

#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/dma-mapping.h>
#include <linux/iommu.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/sizes.h>
#include <linux/bits.h>

#include <linux/ummu_core.h>

#include "obmm_core.h"
#include "obmm_export.h"

/*
 * Test switch. Change to 1, rebuild obmm.ko and reload it.
 * 0 keeps the original host memory-pool export.
 * 1 exports the GPU buffer pinned by obmm_gpu_alloc.
 */
int obmm_export_use_gpu = 0;

/* Updated by the pin ioctl. Kept for log visibility. */
unsigned long long obmm_gpu_export_va = 0;

/* Updated by the pin ioctl. The export size must equal this length. */
unsigned long long obmm_gpu_export_len = 0;

#define OBMM_GPU_PAGE_SHIFT_64K 16
#define OBMM_GPU_PAGE_SIZE_64K (1UL << OBMM_GPU_PAGE_SHIFT_64K)

/*
 * UBMEM-MMU ATE start_addr stores physical-address bits [43:21].
 * A GPU BAR at or above 2^44 is written as a truncated PA, and
 * iommu_map still returns success.
 */
#define OBMM_UBMEM_PA_MASK GENMASK_ULL(43, 21)
#define OBMM_UBMEM_PA_LIMIT (1ULL << 44)

/* Layout matches NVIDIA's nvidia_p2p_page_table, version 0x00020000. */
struct obmm_nv_p2p_page {
	u64 physical_address;
	u32 wreqmb_h;
	u32 rreqmb_h;
	u32 rreqmb_0;
	u32 reserved[3];
};

struct obmm_nv_p2p_page_table {
	u32 version;
	u32 page_size;
	struct obmm_nv_p2p_page **pages;
	u32 entries;
	u8 *gpu_uuid;
	u32 flags;
};

typedef int (*obmm_nv_get_pages_persistent_t)(u64 virtual_address, u64 length,
					      struct obmm_nv_p2p_page_table **page_table,
					      u32 flags);
typedef int (*obmm_nv_put_pages_persistent_t)(u64 virtual_address,
					      struct obmm_nv_p2p_page_table *page_table,
					      u32 flags);

/* symbol_get() needs a declaration. These symbols come from nvidia.ko. */
int nvidia_p2p_get_pages_persistent(u64 virtual_address, u64 length,
				    struct obmm_nv_p2p_page_table **page_table,
				    u32 flags);
int nvidia_p2p_put_pages_persistent(u64 virtual_address,
				    struct obmm_nv_p2p_page_table *page_table,
				    u32 flags);

bool obmm_export_gpu_enabled(void)
{
	return obmm_export_use_gpu == 1;
}

static size_t obmm_nv_page_size(u32 page_size_type)
{
	switch (page_size_type) {
	case 0:
		return PAGE_SIZE;
	case 1:
		return OBMM_GPU_PAGE_SIZE_64K;
	case 2:
		return OBMM_GPU_PAGE_SIZE_64K * 2;
	default:
		return 0;
	}
}

static int obmm_gpu_check_contig(struct obmm_nv_p2p_page_table *table, size_t page_size,
				 phys_addr_t *pa_base)
{
	u32 i;
	phys_addr_t expected;

	if (!table->entries || !table->pages || !table->pages[0])
		return -EINVAL;

	*pa_base = table->pages[0]->physical_address;
	expected = *pa_base;
	for (i = 0; i < table->entries; i++) {
		if (!table->pages[i]) {
			pr_err("obmm_export_gpu: page table entry %u is NULL\n", i);
			return -EINVAL;
		}
		if (table->pages[i]->physical_address != expected) {
			pr_err("obmm_export_gpu: GPU pages are not physically contiguous at entry %u\n",
			       i);
			return -EOPNOTSUPP;
		}
		expected += page_size;
	}
	pr_info("obmm_export_gpu: contiguous pa=0x%llx pages=%u page_size=0x%zx\n",
		(unsigned long long)*pa_base, table->entries, page_size);
	return 0;
}

static DEFINE_MUTEX(obmm_gpu_pin_lock);
static bool obmm_gpu_pinned;
static pid_t obmm_gpu_pin_pid;
static u64 obmm_gpu_pin_va;
static u64 obmm_gpu_pin_len;
static void *obmm_gpu_pin_table;
static phys_addr_t obmm_gpu_pin_pa;

static void obmm_gpu_put_pages(u64 va, void *page_table)
{
	obmm_nv_put_pages_persistent_t put_pages;

	put_pages = symbol_get(nvidia_p2p_put_pages_persistent);
	if (!put_pages) {
		pr_err("obmm_export_gpu: nvidia_p2p_put_pages_persistent is unavailable\n");
		return;
	}
	put_pages(va, page_table, 0);
	symbol_put(nvidia_p2p_put_pages_persistent);
}

int obmm_gpu_pin_test(u64 va, u64 len)
{
	obmm_nv_get_pages_persistent_t get_pages;
	struct obmm_nv_p2p_page_table *table = NULL;
	size_t page_size;
	phys_addr_t pa_base;
	int ret;

	if (!va || !len)
		return -EINVAL;
	if (!IS_ALIGNED(va, OBMM_GPU_PAGE_SIZE_64K) ||
	    !IS_ALIGNED(len, OBMM_GPU_PAGE_SIZE_64K)) {
		pr_err("obmm_export_gpu: va and length must be 64KB aligned\n");
		return -EINVAL;
	}

	mutex_lock(&obmm_gpu_pin_lock);
	if (obmm_gpu_pinned) {
		ret = (obmm_gpu_pin_va == va && obmm_gpu_pin_len == len) ? 0 : -EBUSY;
		mutex_unlock(&obmm_gpu_pin_lock);
		return ret;
	}

	get_pages = symbol_get(nvidia_p2p_get_pages_persistent);
	if (!get_pages) {
		mutex_unlock(&obmm_gpu_pin_lock);
		pr_err("obmm_export_gpu: nvidia_p2p_get_pages_persistent is unavailable\n");
		return -ENODEV;
	}

	pr_info("obmm_export_gpu: pin va=0x%llx len=0x%llx pid=%d\n",
		va, len, current->pid);
	ret = get_pages(va, len, &table, 0);
	symbol_put(nvidia_p2p_get_pages_persistent);
	if (ret) {
		mutex_unlock(&obmm_gpu_pin_lock);
		pr_err("obmm_export_gpu: pin failed ret=%pe\n", ERR_PTR(ret));
		return ret;
	}
	if (!table || (table->version >> 16) != 2) {
		pr_err("obmm_export_gpu: unexpected page table version\n");
		ret = -EINVAL;
		goto err_put;
	}

	page_size = obmm_nv_page_size(table->page_size);
	if (!page_size) {
		pr_err("obmm_export_gpu: unsupported GPU page size type %u\n", table->page_size);
		ret = -EOPNOTSUPP;
		goto err_put;
	}

	ret = obmm_gpu_check_contig(table, page_size, &pa_base);
	if (ret)
		goto err_put;

	obmm_gpu_pinned = true;
	obmm_gpu_pin_pid = current->pid;
	obmm_gpu_pin_va = va;
	obmm_gpu_pin_len = len;
	obmm_gpu_pin_table = table;
	obmm_gpu_pin_pa = pa_base;
	obmm_gpu_export_va = va;
	obmm_gpu_export_len = len;
	mutex_unlock(&obmm_gpu_pin_lock);

	pr_info("obmm_export_gpu: pinned pa=0x%llx len=0x%llx pages=%u\n",
		(unsigned long long)pa_base, len, table->entries);
	return 0;

err_put:
	obmm_gpu_put_pages(va, table);
	mutex_unlock(&obmm_gpu_pin_lock);
	return ret;
}

int obmm_gpu_unpin_test(void)
{
	void *table;
	u64 va;

	mutex_lock(&obmm_gpu_pin_lock);
	if (!obmm_gpu_pinned) {
		mutex_unlock(&obmm_gpu_pin_lock);
		return 0;
	}

	table = obmm_gpu_pin_table;
	va = obmm_gpu_pin_va;
	obmm_gpu_pinned = false;
	obmm_gpu_pin_table = NULL;
	obmm_gpu_pin_va = 0;
	obmm_gpu_pin_len = 0;
	obmm_gpu_pin_pa = 0;
	obmm_gpu_pin_pid = 0;
	mutex_unlock(&obmm_gpu_pin_lock);

	obmm_gpu_put_pages(va, table);
	pr_info("obmm_export_gpu: unpinned va=0x%llx\n", va);
	return 0;
}

/*
 * Build a physical scatterlist for GPU BAR pages.
 * These pages have no struct page, so the PA is stored in sg_dma_address()
 * and sg_page() stays NULL.
 */
static int obmm_gpu_build_phys_sgt(struct obmm_export_region *e_reg)
{
	struct obmm_nv_p2p_page_table *table = e_reg->gpu_page_table;
	struct scatterlist *sg;
	size_t page_size;
	int ret;
	int i;

	if (!table || !table->pages || !table->entries)
		return -EINVAL;

	page_size = obmm_nv_page_size(table->page_size);
	if (!page_size || (u64)table->entries * page_size != e_reg->gpu_contig_len) {
		pr_err("obmm_export_gpu: GPU page table does not match export length\n");
		return -EINVAL;
	}
	if (page_size > UINT_MAX)
		return -EINVAL;

	ret = sg_alloc_table(&e_reg->sgt, table->entries, GFP_KERNEL);
	if (ret) {
		pr_err("obmm_export_gpu: alloc phys sgt failed ret=%pe\n", ERR_PTR(ret));
		return ret;
	}

	for_each_sg(e_reg->sgt.sgl, sg, e_reg->sgt.orig_nents, i) {
		if (!table->pages[i]) {
			pr_err("obmm_export_gpu: GPU page table entry %d is NULL\n", i);
			sg_free_table(&e_reg->sgt);
			return -EINVAL;
		}
		sg_set_page(sg, NULL, page_size, 0);
		sg_dma_address(sg) = table->pages[i]->physical_address;
		sg_dma_len(sg) = page_size;
	}

	pr_info("obmm_export_gpu: phys sgt ready nents=%u pa=0x%llx len=0x%lx page_size=0x%zx\n",
		e_reg->sgt.nents, (unsigned long long)e_reg->gpu_contig_pa,
		e_reg->gpu_contig_len, page_size);
	return 0;
}

/*
 * UBMEM-MMU accepts one contiguous mapping per domain, and both the
 * physical address and size must be aligned to 2MB. GPU pages are 64KB,
 * so coalesce the physical scatterlist and map that single range.
 */
static int obmm_gpu_phys_sg_range(struct obmm_export_region *e_reg,
				  phys_addr_t *pa, size_t *len)
{
	struct scatterlist *sg;
	phys_addr_t start = 0;
	phys_addr_t next = 0;
	size_t total = 0;
	int i;

	for_each_sg(e_reg->sgt.sgl, sg, e_reg->sgt.nents, i) {
		phys_addr_t entry_pa = (phys_addr_t)sg_dma_address(sg);
		size_t entry_len = sg_dma_len(sg);

		if (sg_page(sg)) {
			pr_err("obmm_export_gpu: phys sg entry %d still has a page\n", i);
			return -EINVAL;
		}
		if (!entry_len) {
			pr_err("obmm_export_gpu: phys sg entry %d has zero length\n", i);
			return -EINVAL;
		}
		if (i == 0) {
			start = entry_pa;
		} else if (entry_pa != next) {
			pr_err("obmm_export_gpu: GPU physical range is not contiguous at entry %d\n",
			       i);
			return -EOPNOTSUPP;
		}
		next = entry_pa + entry_len;
		total += entry_len;
	}

	if (!total || total != e_reg->gpu_contig_len || start != e_reg->gpu_contig_pa) {
		pr_err("obmm_export_gpu: phys sg range does not match pinned GPU buffer\n");
		return -EINVAL;
	}

	*pa = start;
	*len = total;
	return 0;
}

static int obmm_gpu_map_phys_sg(struct obmm_export_region *e_reg, unsigned long iova)
{
	struct iommu_domain *domain;
	phys_addr_t pa;
	size_t len;
	int ret;

	ret = obmm_gpu_phys_sg_range(e_reg, &pa, &len);
	if (ret)
		return ret;

	if (!IS_ALIGNED(iova | pa | len, SZ_2M)) {
		pr_err("obmm_export_gpu: GPU map is not 2MB aligned iova=0x%lx pa=0x%llx len=0x%zx\n",
		       iova, (unsigned long long)pa, len);
		return -EINVAL;
	}

	if (pa >= OBMM_UBMEM_PA_LIMIT || len > OBMM_UBMEM_PA_LIMIT - pa) {
		pr_err("obmm_export_gpu: GPU PA 0x%llx len=0x%zx is outside the UBMEM-MMU ATE range below 2^44; truncated PA would be 0x%llx\n",
		       (unsigned long long)pa, len,
		       (unsigned long long)(pa & OBMM_UBMEM_PA_MASK));
		return -ERANGE;
	}

	domain = iommu_get_domain_for_dev(e_reg->ummu_dev);
	if (!domain) {
		pr_err("obmm_export_gpu: no IOMMU domain for UMMU device\n");
		return -ENOENT;
	}

	ret = iommu_map(domain, iova, pa, len,
			IOMMU_READ | IOMMU_WRITE | IOMMU_MMIO, GFP_KERNEL);
	if (ret) {
		pr_err("obmm_export_gpu: iommu_map failed iova=0x%lx pa=0x%llx len=0x%zx ret=%pe\n",
		       iova, (unsigned long long)pa, len, ERR_PTR(ret));
		return ret;
	}

	pr_info("obmm_export_gpu: mapped contiguous phys range iova=0x%lx pa=0x%llx len=0x%zx\n",
		iova, (unsigned long long)pa, len);
	return 0;
}

static void obmm_gpu_unmap_phys_sg(struct obmm_export_region *e_reg)
{
	struct iommu_domain *domain;
	size_t unmapped;

	domain = iommu_get_domain_for_dev(e_reg->ummu_dev);
	if (!domain) {
		pr_err("obmm_export_gpu: no IOMMU domain when unmapping GPU memory\n");
		return;
	}

	unmapped = iommu_unmap(domain, e_reg->gpu_dma, e_reg->gpu_contig_len);
	if (unmapped != e_reg->gpu_contig_len)
		pr_err("obmm_export_gpu: iommu_unmap incomplete expected=0x%lx actual=0x%zx\n",
		       e_reg->gpu_contig_len, unmapped);
}

int alloc_export_memory_gpu(struct obmm_export_region *e_reg)
{
	int ret;

	mutex_lock(&obmm_gpu_pin_lock);
	if (!obmm_gpu_pinned || !obmm_gpu_pin_table) {
		mutex_unlock(&obmm_gpu_pin_lock);
		pr_err("obmm_export_gpu: run the new obmm_gpu_alloc first so it can pin the buffer\n");
		return -EINVAL;
	}
	if (e_reg->region.mem_size != obmm_gpu_pin_len) {
		pr_err("obmm_export_gpu: export size 0x%llx does not match pinned length 0x%llx\n",
		       e_reg->region.mem_size, obmm_gpu_pin_len);
		mutex_unlock(&obmm_gpu_pin_lock);
		return -EINVAL;
	}

	e_reg->from_gpu = true;
	e_reg->gpu_va = obmm_gpu_pin_va;
	e_reg->gpu_page_table = obmm_gpu_pin_table;
	e_reg->gpu_contig_pa = obmm_gpu_pin_pa;
	e_reg->gpu_contig_len = obmm_gpu_pin_len;
	pr_info("obmm_export_gpu: export uses pinned va=0x%llx pa=0x%llx len=0x%llx pid=%d\n",
		obmm_gpu_pin_va, (unsigned long long)obmm_gpu_pin_pa,
		obmm_gpu_pin_len, obmm_gpu_pin_pid);

	ret = obmm_gpu_build_phys_sgt(e_reg);
	mutex_unlock(&obmm_gpu_pin_lock);
	if (ret) {
		e_reg->from_gpu = false;
		e_reg->gpu_page_table = NULL;
		return ret;
	}
	return 0;
}

int map_export_memory_gpu(struct obmm_export_region *e_reg)
{
	struct iova_slot *slot;
	dma_addr_t iova = 0;
	size_t iova_size = 0;
	int ret;

	if (!e_reg->from_gpu || !e_reg->ummu_dev || !e_reg->sgt.sgl)
		return -EINVAL;

	slot = dma_alloc_iova(e_reg->ummu_dev, e_reg->gpu_contig_len, 0, &iova, &iova_size);
	if (IS_ERR(slot)) {
		pr_err("obmm_export_gpu: dma_alloc_iova failed ret=%pe\n", slot);
		return PTR_ERR(slot);
	}
	if (iova_size < e_reg->gpu_contig_len) {
		pr_err("obmm_export_gpu: allocated IOVA size 0x%zx is smaller than 0x%lx\n",
		       iova_size, e_reg->gpu_contig_len);
		dma_free_iova(slot);
		return -ENOMEM;
	}

	ret = obmm_gpu_map_phys_sg(e_reg, iova);
	if (ret) {
		pr_err("obmm_export_gpu: map phys sg failed ret=%pe\n", ERR_PTR(ret));
		dma_free_iova(slot);
		return ret;
	}

	e_reg->gpu_iova_slot = slot;
	e_reg->gpu_dma = iova;
	e_reg->uba = iova;
	pr_info("obmm_export_gpu: mapped phys sg pa=0x%llx uba=0x%llx len=0x%lx nents=%u\n",
		(unsigned long long)e_reg->gpu_contig_pa, (unsigned long long)e_reg->uba,
		e_reg->gpu_contig_len, e_reg->sgt.nents);
	return 0;
}

void unmap_export_memory_gpu(struct obmm_export_region *e_reg)
{
	if (!e_reg->from_gpu || !e_reg->gpu_iova_slot)
		return;

	obmm_gpu_unmap_phys_sg(e_reg);
	dma_free_iova(e_reg->gpu_iova_slot);
	e_reg->gpu_iova_slot = NULL;
	e_reg->gpu_dma = 0;
}

void free_export_memory_gpu(struct obmm_export_region *e_reg)
{
	if (!e_reg->from_gpu)
		return;

	if (e_reg->sgt.sgl)
		sg_free_table(&e_reg->sgt);

	/* The allocating process owns the persistent pin. */
	e_reg->gpu_page_table = NULL;
	pr_info("obmm_export_gpu: export released va=0x%llx\n", e_reg->gpu_va);
}
