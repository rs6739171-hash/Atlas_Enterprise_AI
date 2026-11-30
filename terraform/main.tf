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

resource "aws_s3_bucket_cors_configuration" "atlas-enterprise-ai" {
  bucket = aws_s3_bucket.atlas-enterprise-ai.id

  cors_rule {
    allowed_headers = ["*"]
    allowed_methods = ["PUT"]
    allowed_origins = [
      "http://127.0.0.1:8000",
      "http://localhost:8000",
    ]
    expose_headers  = ["ETag"]
    max_age_seconds = 3000
  }
}




