"""Read-only GPU server preflight for a future Isaac Lab installation."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class GPUInfo:
    name: str
    driver_version: str
    memory_total_mb: int


@dataclass(frozen=True)
class HardwareReport:
    operating_system: str
    architecture: str
    cpu_count: int
    ram_gb: float
    free_disk_gb: float
    torch_version: str
    torch_cuda_available: bool
    torch_cuda_version: str | None
    gpus: tuple[GPUInfo, ...]


def total_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0.0
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024**2
    return 0.0


def query_nvidia_gpus() -> tuple[GPUInfo, ...]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return ()
    completed = subprocess.run(
        [
            executable,
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return ()
    gpus = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3:
            gpus.append(GPUInfo(fields[0], fields[1], int(fields[2])))
    return tuple(gpus)


def collect_hardware_report() -> HardwareReport:
    disk = shutil.disk_usage(Path.cwd())
    return HardwareReport(
        operating_system=platform.platform(),
        architecture=platform.machine(),
        cpu_count=int(__import__("os").cpu_count() or 0),
        ram_gb=total_ram_gb(),
        free_disk_gb=disk.free / 1024**3,
        torch_version=torch.__version__,
        torch_cuda_available=torch.cuda.is_available(),
        torch_cuda_version=torch.version.cuda,
        gpus=query_nvidia_gpus(),
    )


def assess_for_full_isaac_lab(report: HardwareReport) -> tuple[str, ...]:
    findings: list[str] = []
    if not report.gpus:
        findings.append("BLOCKED: no NVIDIA GPU detected")
    elif max(gpu.memory_total_mb for gpu in report.gpus) < 16 * 1024:
        findings.append("BLOCKED: less than the recommended 16 GB GPU VRAM")
    else:
        findings.append("PASS: at least one GPU has 16 GB or more VRAM")
    # A nominal 32 GiB machine commonly exposes about 31 GiB after firmware and
    # kernel reservations, so allow that small reporting difference.
    if report.ram_gb < 31:
        findings.append("BLOCKED: less than approximately 32 GB system RAM")
    else:
        findings.append("PASS: system RAM is approximately 32 GB or more")
    if report.architecture != "x86_64":
        findings.append("CHECK: architecture is not x86_64; support differs by platform")
    else:
        findings.append("PASS: x86_64 architecture")
    if not report.torch_cuda_available:
        findings.append("CHECK: current PyTorch cannot access CUDA")
    else:
        findings.append("PASS: current PyTorch can access CUDA")
    return tuple(findings)


def main() -> None:
    report = collect_hardware_report()
    print("Read-only hardware report:")
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    print("\nIsaac Lab readiness findings:")
    for finding in assess_for_full_isaac_lab(report):
        print(f"  {finding}")
    print("\nNo packages, drivers, or system files were changed.")


if __name__ == "__main__":
    main()
