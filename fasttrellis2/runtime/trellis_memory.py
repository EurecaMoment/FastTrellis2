"""Fast device/process accounting without starting nvidia-smi for every request."""
import ctypes
import os


class MemoryInfo(ctypes.Structure):
    _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]


class ProcessInfo(ctypes.Structure):
    _fields_=[('pid',ctypes.c_uint),('used',ctypes.c_ulonglong),
              ('gpu_instance',ctypes.c_uint),('compute_instance',ctypes.c_uint)]


class DeviceMemory:
    def __init__(self,device):
        import torch
        self.nvml=ctypes.CDLL('libixml.so' if getattr(torch, 'corex', False)
                              else 'libnvidia-ml.so.1')
        self._check(self.nvml.nvmlInit_v2())
        self.handle=ctypes.c_void_p()
        if str(device).isdigit():
            self._check(self.nvml.nvmlDeviceGetHandleByIndex_v2(
                int(device), ctypes.byref(self.handle)))
        else:
            self._check(self.nvml.nvmlDeviceGetHandleByUUID(
                str(device).encode(), ctypes.byref(self.handle)))

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError(f'NVML memory query failed with status {status}')

    def snapshot(self):
        memory=MemoryInfo()
        self._check(self.nvml.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(memory)))
        count=ctypes.c_uint(64)
        processes=(ProcessInfo*64)()
        status=self.nvml.nvmlDeviceGetComputeRunningProcesses_v2(
            self.handle,ctypes.byref(count),processes)
        if status and hasattr(self.nvml, 'nvmlDeviceGetComputeRunningProcesses'):
            class LegacyProcessInfo(ctypes.Structure):
                _fields_=[('pid',ctypes.c_uint),('used',ctypes.c_ulonglong)]
            count=ctypes.c_uint(64)
            processes=(LegacyProcessInfo*64)()
            status=self.nvml.nvmlDeviceGetComputeRunningProcesses(
                self.handle,ctypes.byref(count),processes)
        self._check(status)
        own=sum(processes[i].used for i in range(count.value) if processes[i].pid==os.getpid())
        return {'total_bytes':memory.total,'free_bytes':memory.free,'process_bytes':own}

    def admit(self,reserved_bytes,budget_bytes,limit_bytes=50_000_000_000):
        current=self.snapshot()
        additional=max(0,budget_bytes-reserved_bytes)
        # NVML already charges the CUDA context and native workspaces to the process.
        # Reserve only their remaining allowance, alongside PyTorch's remaining budget.
        native_used = max(0, current['process_bytes'] - reserved_bytes)
        additional += max(0, 2 * 1024**3 - native_used)
        headroom = 2 * 1024**3
        if current['process_bytes'] + additional > limit_bytes:
            raise RuntimeError('Request would exceed the 50 GB process memory budget')
        if current['free_bytes'] < additional + headroom:
            gib = 1024**3
            raise MemoryError(f"GPU capacity: {current['free_bytes']/gib:.2f} GiB free, "
                              f"{(additional + headroom)/gib:.2f} GiB needed including headroom "
                              f"({reserved_bytes/gib:.2f} GiB already reserved by PyTorch)")
        return current
