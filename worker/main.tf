terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "6.72.0"
    }
    local = {
      source  = "hashicorp/local"
      version = "~> 2.5"
    }
  }
}

variable "bucket_name" {
  description = "Optional S3 bucket name override; defaults to bucket_name output from ../terraform/terraform.tfstate."
  type        = string
  default     = null
}

variable "aws_profile" {
  description = "Optional AWS CLI shared config/credentials profile name."
  type        = string
  default     = null
}

data "terraform_remote_state" "infra" {
  count   = var.bucket_name == null ? 1 : 0
  backend = "local"

  config = {
    path = "${path.module}/../terraform/terraform.tfstate"
  }
}

locals {
  # Inherit the AWS region defined in ../terraform/main.tf.
  aws_region = regex(
    "region\\s*=\\s*\"([^\"]+)\"",
    file("${path.module}/../terraform/main.tf"),
  )[0]

  bucket_name = coalesce(
    var.bucket_name,
    try(data.terraform_remote_state.infra[0].outputs.bucket_name, null),
  )

  download_dir = "${path.module}/downloads"
}

provider "aws" {
  region  = local.aws_region
  profile = var.aws_profile
}

data "aws_s3_objects" "docs" {
  bucket = local.bucket_name
}

locals {
  doc_keys = toset([
    for k in data.aws_s3_objects.docs.keys : k
    if endswith(lower(k), ".pdf")
    || endswith(lower(k), ".docx")
    || endswith(lower(k), ".doc")
  ])
}

data "aws_s3_object" "doc_files" {
  for_each      = local.doc_keys
  bucket        = local.bucket_name
  key           = each.value
  download_body = true
}

resource "local_file" "downloaded_docs" {
  for_each       = data.aws_s3_object.doc_files
  filename       = "${local.download_dir}/${each.key}"
  content_base64 = each.value.body_base64
}

output "source_bucket" {
  description = "S3 bucket read from ../terraform state"
  value       = local.bucket_name
}

output "downloaded_files" {
  description = "Local paths of PDF/document files downloaded into worker/downloads"
  value       = sort([for f in local_file.downloaded_docs : f.filename])
}
