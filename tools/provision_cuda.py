#!/usr/bin/env python3
"""Build the pinned CUDA + Serial Kokkos package from an offline release archive."""

import argparse
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from validate_serial import (ARCHIVE, COMMON_OPTIONS, MANIFEST, PACKAGE_DIR, RELEASE, REVISION, SHA256,
                             VERSION, command, digest, kokkos_options, now, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--arch", required=True, help="one Kokkos GPU token, e.g. ADA89")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    prefix = args.prefix.absolute()
    if prefix.exists() or not re.fullmatch(r"[A-Z]+[0-9]+[A-Z]?", args.arch):
        parser.error("supply a new installation prefix and one Kokkos GPU architecture")
    if digest(args.archive) != SHA256:
        parser.error("Kokkos archive SHA-256 differs from the repository lock")
    flags = {key: os.environ[key] for key in ("CXXFLAGS", "LDFLAGS", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
             if key in os.environ}
    for value in flags.values():
        if (re.search(r"(?:^|[\s,=])(?:-arch|-gencode|-code|--gpu-code|--gpu-architecture|--generate-code|"
                      r"-ccbin|--compiler-bindir|-rdc|--relocatable-device-code)(?:[=\s,]|$)", value)
                or "_GLIBCXX_USE_CXX11_ABI" in value):
            parser.error("supply architecture and compiler through the locked Kokkos profile")
    host = Path(os.environ.get("NVCC_WRAPPER_DEFAULT_COMPILER", ""))
    toolkit = Path(os.environ.get("CUDA_ROOT", ""))
    if not host.is_absolute() or not toolkit.is_absolute():
        parser.error("NVCC_WRAPPER_DEFAULT_COMPILER and CUDA_ROOT must be absolute paths")
    nvcc = toolkit / "bin/nvcc"
    environment = {"host": str(host.resolve(strict=True)), "nvcc": str(nvcc.resolve(strict=True)),
                   "host_sha256": digest(host), "nvcc_sha256": digest(nvcc)}
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kokkos-cuda-", dir=prefix.parent) as directory:
        work = Path(directory)
        shutil.unpack_archive(args.archive, work)
        source = work / f"kokkos-{VERSION}"
        build, staged = work / "build", work / "install"
        log = prefix.parent / f"{prefix.name}.provision.log"
        options = [option for option in kokkos_options(False) if not option.startswith("-DKokkos_ENABLE_CUDA=")]
        options += ["-DKokkos_ENABLE_CUDA=ON", f"-DKokkos_ARCH_{args.arch}=ON",
                    "-DKokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=OFF",
                    "-DKokkos_ENABLE_MULTIPLE_CMAKE_LANGUAGES=OFF",
                    "-DKokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE=OFF"]
        command(["cmake", "-S", source, "-B", build, *COMMON_OPTIONS, *options,
                 "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={source}/bin/nvcc_wrapper",
                 f"-DCUDAToolkit_ROOT={toolkit}", f"-DCMAKE_INSTALL_PREFIX={prefix}"], log)
        command(["cmake", "--build", build, "--parallel", args.jobs], log)
        command(["cmake", "--install", build, "--prefix", staged], log)
        notices = staged / "share/nexora-kokkos-provenance"
        notices.mkdir(parents=True)
        for name in ("LICENSE", "COPYRIGHT.md"):
            shutil.copyfile(source / name, notices / name)
        config = staged / PACKAGE_DIR
        exported = (config / "KokkosConfigCommon.cmake").read_text()
        arch = re.search(r"set\(Kokkos_CUDA_ARCHITECTURES ([0-9]+)\)", exported)
        if not arch or f"set(Kokkos_ARCH {args.arch})" not in exported:
            raise ValueError("Kokkos did not export the requested single GPU architecture")
        record = {"source": {"version": VERSION, "commit": REVISION, "sha256": SHA256,
                             "archive": RELEASE + ARCHIVE, "license": "Apache-2.0 WITH LLVM-exception",
                             "patches": []},
                  "arch": args.arch, "cuda_arch": arch[1], "toolchain": environment,
                  "toolchain_environment": flags,
                  "wrapper_sha256": digest(source / "bin/nvcc_wrapper"),
                  "host_version": subprocess.check_output([host, "--version"], text=True).strip(),
                  "nvcc_version": subprocess.check_output([nvcc, "--version"], text=True).strip(),
                  "platform": platform.platform(), "options": COMMON_OPTIONS + options,
                  "provisioned_at": now(),
                  "installed_files": {p.relative_to(staged).as_posix(): digest(p)
                                      for p in sorted(staged.rglob("*")) if p.is_file()}}
        write_json(staged / MANIFEST, record)
        staged.rename(prefix)


if __name__ == "__main__":
    main()
