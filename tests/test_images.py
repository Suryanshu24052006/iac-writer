import fnmatch

import pytest

from iac_writer.images import images


@pytest.mark.parametrize("owner, pattern, arch", [
    (None, "*ubuntu-noble-24.04-amd64-server-*", "x86_64"),
    (None, "amzn2-ami-hvm-*-x86_64-gp2", "x86_64"),
    (None, "al2023-ami-*-x86_64", "x86_64"),
    (None, "amzn2-ami-hvm-*-arm64-gp2", "arm64"),
    ("099720109477", "ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*", "x86_64"),
    ("099720109477", "ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*", "x86_64"),
    ("309956199498", "RHEL-9*", "x86_64"),
    (None, "Windows_Server-2022-English-Full-Base-*", "x86_64"),
])
def test_common_lookups_find_an_image(owner, pattern, arch):
    assert any(fnmatch.fnmatchcase(i["name"], pattern) and i["architecture"] == arch and owner in (None, i["owner_id"])
               for i in images())


def test_ids_are_unique():
    assert len({i["ami_id"] for i in images()}) == len(images())
