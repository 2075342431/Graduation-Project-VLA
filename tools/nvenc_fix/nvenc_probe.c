/* Minimal NVENC open-session probe: reproduces NV_ENC_ERR_UNSUPPORTED_DEVICE
 * in multi-GPU containers (driver >=570) and verifies libnvenc_fix.so.
 * Build: gcc -O2 -I<ffnvcodec include root> -o nvenc_probe nvenc_probe.c -lcuda -lnvidia-encode
 */
#include <stdio.h>
#include <cuda.h>
#include "ffnvcodec/nvEncodeAPI.h"

int main(void) {
    CUresult cr = cuInit(0);
    if (cr != CUDA_SUCCESS) { printf("cuInit failed: %d\n", (int)cr); return 1; }

    CUdevice dev;
    cr = cuDeviceGet(&dev, 0);
    if (cr != CUDA_SUCCESS) { printf("cuDeviceGet failed: %d\n", (int)cr); return 1; }

    CUcontext ctx;
    cr = cuCtxCreate_v2(&ctx, 0, dev);
    if (cr != CUDA_SUCCESS) { printf("cuCtxCreate failed: %d\n", (int)cr); return 1; }

    NV_ENCODE_API_FUNCTION_LIST fl = {0};
    fl.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS st = NvEncodeAPICreateInstance(&fl);
    if (st != NV_ENC_SUCCESS) { printf("NvEncodeAPICreateInstance failed: %d\n", (int)st); return 1; }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS p = {0};
    p.version    = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    p.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    p.device     = (void *)ctx;
    p.apiVersion = NVENCAPI_VERSION;

    void *sess = NULL;
    st = fl.nvEncOpenEncodeSessionEx(&p, &sess);
    printf("nvEncOpenEncodeSessionEx -> %d (%s)\n", (int)st,
           st == NV_ENC_SUCCESS ? "SUCCESS" :
           st == NV_ENC_ERR_UNSUPPORTED_DEVICE ? "UNSUPPORTED_DEVICE" : "other");
    return st == NV_ENC_SUCCESS ? 0 : 2;
}
