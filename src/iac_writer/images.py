"""Server images for the offline AWS, so that a correct `data "aws_ami"` lookup finds something.

moto ships only some of the images people look up. Without the rest, correct code fails to plan.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

AMAZON, CANONICAL, REDHAT, DEBIAN, MICROSOFT = "137112412989", "099720109477", "309956199498", "136693071363", "801119661308"
UBUNTU = {"trusty-14.04": "ssd", "xenial-16.04": "ssd", "bionic-18.04": "ssd", "focal-20.04": "ssd", "jammy-22.04": "ssd",
          "noble-24.04": "ssd-gp3"}
ARCH = {"x86_64": "amd64", "arm64": "arm64"}


def names() -> list[tuple[str, str, str]]:
    """(name, owner, architecture) of each image."""
    out = []
    for arch, deb in ARCH.items():
        out += [(f"amzn2-ami-hvm-2.0.20251014.0-{arch}-{disk}", AMAZON, arch) for disk in ("gp2", "ebs")]
        out += [(f"amzn2-ami-kernel-5.10-hvm-2.0.20251014.0-{arch}-gp2", AMAZON, arch),
                (f"al2023-ami-2023.9.20251014.0-kernel-6.1-{arch}", AMAZON, arch),
                (f"al2023-ami-minimal-2023.9.20251014.0-kernel-6.1-{arch}", AMAZON, arch),
                (f"amzn2-ami-ecs-hvm-2.0.20251014-{arch}-ebs", "591542846629", arch),
                (f"al2023-ami-ecs-hvm-2023.0.20251014-kernel-6.1-{arch}", "591542846629", arch),
                (f"RHEL-9.4.0_HVM-20251014-{arch}-0-Hourly2-GP3", REDHAT, arch),
                (f"RHEL-8.10.0_HVM-20251014-{arch}-0-Hourly2-GP3", REDHAT, arch),
                (f"debian-11-{deb}-20251014-2265", DEBIAN, arch),
                (f"debian-12-{deb}-20251014-2265", DEBIAN, arch)]
        out += [(f"ubuntu/images/hvm-{disk}/ubuntu-{release}-{deb}-server-20251015", CANONICAL, arch)
                for release, disk in UBUNTU.items()]
    out += [("amzn-ami-hvm-2018.03.0.20231218.0-x86_64-gp2", AMAZON, "x86_64")]
    out += [(f"Windows_Server-{year}-English-Full-Base-2025.10.15", MICROSOFT, "x86_64") for year in (2016, 2019, 2022, 2025)]
    return out


def images() -> list[dict]:
    return [
        {
            "ami_id": "ami-" + hashlib.sha256(name.encode()).hexdigest()[:17],
            "name": name, "description": name, "owner_id": owner, "architecture": arch, "public": True,
            "virtualization_type": "hvm", "hypervisor": "xen", "image_type": "machine", "state": "available",
            "platform": "windows" if name.startswith("Windows") else None,
            "root_device_type": "ebs", "root_device_name": "/dev/sda1" if owner in (CANONICAL, REDHAT, MICROSOFT) else "/dev/xvda",
            "sriov": "simple", "creation_date": "2025-10-15T00:00:00.000Z",
        }
        for name, owner, arch in names()
    ]


def write_images(path: Path) -> Path:
    """The image list for moto's MOTO_AMIS_PATH: moto's own images plus these. Run where moto is installed."""
    from moto.ec2.models.amis import AMIS

    path.write_text(json.dumps([*AMIS, *images()], default=str), encoding="utf-8")
    return path
