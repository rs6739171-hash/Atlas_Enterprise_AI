terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "6.72.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "3.6.0"
    }
  }
}

provider "aws" {
  region = "ap-south-1"
}

resource "random_id" "rand_id" {
  byte_length = 8
}

resource "aws_s3_bucket" "atlas-enterprise-ai" {
  bucket = "atlas-enterprise-ai${random_id.rand_id.hex}"
}

resource "aws_s3_bucket_public_access_block" "atlas-enterprise-ai" {
  bucket = aws_s3_bucket.atlas-enterprise-ai.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_cors_configuration" "atlas-enterprise-ai" {
  bucket = aws_s3_bucket.atlas-enterprise-ai.id

  cors_rule {
    allowed_headers = ["*"]
    allowed_methods = ["PUT", "GET", "HEAD"]
    allowed_origins = [
      "http://127.0.0.1:8000",
      "http://localhost:8000",
      "http://13.234.48.70:8000",
    ]
    expose_headers  = ["ETag"]
    max_age_seconds = 3600
  }
}

locals {
  atlas_docs_dir = "${path.module}/../ATLAS_DOCS"
  pdf_files = toset([
    for f in fileset(local.atlas_docs_dir, "**/*") : f
    if endswith(lower(f), ".pdf")
  ])
}

resource "aws_s3_object" "atlas_docs_pdfs" {
  for_each = local.pdf_files

  bucket       = aws_s3_bucket.atlas-enterprise-ai.id
  key          = each.value
  source       = "${local.atlas_docs_dir}/${each.value}"
  content_type = "application/pdf"
  etag         = filemd5("${local.atlas_docs_dir}/${each.value}")
}

output "bucket_name" {
  description = "Name of the S3 bucket storing Atlas Enterprise AI documents"
  value       = aws_s3_bucket.atlas-enterprise-ai.bucket
}

output "bucket_arn" {
  description = "ARN of the S3 bucket storing Atlas Enterprise AI documents"
  value       = aws_s3_bucket.atlas-enterprise-ai.arn
}

output "uploaded_pdfs" {
  description = "S3 object keys for PDFs uploaded from ATLAS_DOCS"
  value       = sort(keys(aws_s3_object.atlas_docs_pdfs))
}
