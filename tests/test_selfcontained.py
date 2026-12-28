import pytest

from iac_writer.selfcontained import problems

BUCKET = 'resource "aws_s3_bucket" "a" {\n  bucket = "x"\n}\n'


@pytest.mark.parametrize(
    "extra, reason",
    [
        ('output "o" { value = var.name }', "undeclared variable"),
        ('variable "name" {\n  type = string\n}', "without a default"),
        ('module "m" { source = "./m" }', "module"),
        ('output "o" { value = local.x }', "undeclared local"),
        ('output "o" { value = data.aws_ami.u.id }', "undeclared data"),
        ('output "o" { value = "${aws_vpc.main.id}" }', "undeclared resource"),
        ('output "o" { value = file("key.pub") }', "local file"),
        ('# a comment\noutput "o" { value = var.name }', "undeclared variable"),
        ('/* a */ output "o" { value = var.name } /* b */', "undeclared variable"),
    ],
)
def test_rejects_files_that_need_something_else(extra, reason):
    assert reason in " ".join(problems(BUCKET + extra))


@pytest.mark.parametrize(
    "extra",
    [
        "",
        'variable "n" {\n  type = object({ a = string })\n  default = { a = "b" }\n}\noutput "o" { value = var.n }',
        'locals {\n  x = 1\n}\noutput "o" { value = local.x }',
        'data "aws_ami" "u" {}\noutput "o" { value = data.aws_ami.u.id }',
        'output "o" { value = aws_s3_bucket.a.arn }',
        "# uses var.other and aws_vpc.main\n",
        '/* module "m" {} */',
        'output "o" { value = "https://example.com/#top" }',
    ],
)
def test_accepts_files_that_stand_alone(extra):
    assert problems(BUCKET + extra) == []
