/*
 * nvidia_gpu_filter.c - LD_PRELOAD interposer for the multi-GPU container
 * NVENC bug (driver >= 570).
 *
 * libnvidia-encode queries the kernel RM for the full host GPU list
 * (NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS, RM control 0x0201) and then tries to
 * peer-init every GPU in the list. Inside a container only a subset of
 * /dev/nvidiaN nodes exists, the peer-init fails and NVENC returns
 * NV_ENC_ERR_UNSUPPORTED_DEVICE.
 *
 * This shim lets the ioctl pass through, then rewrites the returned gpuId
 * array so it contains only GPUs whose /dev/nvidiaN node exists here.
 * Mapping gpuId -> /dev/nvidiaN: gpuId carries the PCI bus in bits 8..15;
 * /proc/driver/nvidia/gpus/<pci>/information gives "Device Minor: N".
 * If anything is ambiguous the response is left untouched (fail-safe).
 *
 * Build:   gcc -shared -fPIC -O2 -o libnvidia_gpu_filter.so nvidia_gpu_filter.c -ldl
 * Usage:   LD_PRELOAD=/path/libnvidia_gpu_filter.so <app>
 * Debug:   NVIDIA_GPU_FILTER_DEBUG=1 (stderr) or a file path
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define RM_ESCAPE_CONTROL 0x2Au
#define GPU_GET_ATTACHED_IDS 0x0201u
#define MAX_ATTACHED_GPUS 32
#define INVALID_GPU_ID 0xFFFFFFFFu

typedef struct {
    uint32_t hClient;
    uint32_t hObject;
    uint32_t cmd;
    uint32_t flags;
    void    *params __attribute__((aligned(8)));
    uint32_t paramsSize;
    uint32_t status;
} nvos54_t;

typedef struct {
    uint32_t gpuIds[MAX_ATTACHED_GPUS];
} attached_ids_t;

static int      (*real_ioctl)(int, unsigned long, ...);
static FILE     *dbg;
static int       dbg_done;

static void dbg_open(void) {
    if (dbg_done) return;
    dbg_done = 1;
    const char *v = getenv("NVIDIA_GPU_FILTER_DEBUG");
    if (!v || !*v) return;
    if (!strcmp(v, "1") || !strcmp(v, "stderr")) { dbg = stderr; return; }
    dbg = fopen(v, "a");
    if (!dbg) dbg = stderr;
}

static void logf_(const char *fmt, ...) {
    dbg_open();
    if (!dbg) return;
    va_list ap;
    va_start(ap, fmt);
    fputs("[gpu_filter] ", dbg);
    vfprintf(dbg, fmt, ap);
    fputc('\n', dbg);
    fflush(dbg);
    va_end(ap);
}

static int node_present(int minor) {
    char p[32];
    snprintf(p, sizeof p, "/dev/nvidia%d", minor);
    return access(p, F_OK) == 0;
}

/* Map PCI bus number -> device minor using /proc/driver/nvidia/gpus. */
static int minor_for_bus(unsigned bus) {
    DIR *d = opendir("/proc/driver/nvidia/gpus");
    if (!d) return -1;
    int result = -1;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        unsigned dom, b, slot, fn;
        if (e->d_name[0] == '.') continue;
        if (sscanf(e->d_name, "%x:%x:%x.%x", &dom, &b, &slot, &fn) != 4) continue;
        if (b != bus) continue;
        char path[320];
        snprintf(path, sizeof path, "/proc/driver/nvidia/gpus/%s/information", e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        char line[256];
        int minor = -1;
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "Device Minor: %d", &minor) == 1) break;
        fclose(f);
        if (minor >= 0) { result = minor; break; }
    }
    closedir(d);
    return result;
}

int ioctl(int fd, unsigned long req, ...) {
    if (!real_ioctl) {
        real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
        if (!real_ioctl) _exit(127);
    }

    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);

    int rc = real_ioctl(fd, req, arg);
    if (rc != 0) return rc;
    if (_IOC_NR(req) != RM_ESCAPE_CONTROL) return rc;

    nvos54_t *c = (nvos54_t *)arg;
    if (!c || !c->params || c->cmd != GPU_GET_ATTACHED_IDS || c->status != 0)
        return rc;
    if (c->paramsSize < sizeof(attached_ids_t)) return rc;

    attached_ids_t *ids = (attached_ids_t *)c->params;
    int n = 0;
    while (n < MAX_ATTACHED_GPUS && ids->gpuIds[n] != INVALID_GPU_ID) n++;
    if (n <= 1) return rc;

    uint32_t keep[MAX_ATTACHED_GPUS];
    int kept = 0, unknown = 0;
    for (int i = 0; i < n; i++) {
        unsigned bus = (ids->gpuIds[i] >> 8) & 0xFFu;
        int minor = minor_for_bus(bus);
        if (minor < 0) { unknown++; continue; }
        if (!node_present(minor)) { logf_("drop gpuId 0x%x (bus 0x%02x, minor %d absent)", ids->gpuIds[i], bus, minor); continue; }
        logf_("keep gpuId 0x%x (bus 0x%02x, minor %d)", ids->gpuIds[i], bus, minor);
        keep[kept++] = ids->gpuIds[i];
    }

    if (unknown || kept == 0) {
        logf_("not filtering (%d/%d unresolved)", unknown, n);
        return rc;
    }

    for (int i = 0; i < kept; i++) ids->gpuIds[i] = keep[i];
    for (int i = kept; i < MAX_ATTACHED_GPUS; i++) ids->gpuIds[i] = INVALID_GPU_ID;
    logf_("filtered attached ids %d -> %d", n, kept);
    return rc;
}
