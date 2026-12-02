# Deployment infrastructure in existing VPC (no IAM users created; no terraform apply executed).

variable "vpc_id" {
  description = "Existing AWS VPC ID where subnet and EC2 resources will be created."
  type        = string
  default     = "vpc-06a50bf08238b2546"
}

variable "availability_zone" {
  description = "Availability Zone for the application subnet."
  type        = string
  default     = "ap-south-1a"
}

variable "subnet_cidr" {
  description = "Optional CIDR block for the new subnet; defaults to a /4-split block inside the VPC CIDR."
  type        = string
  default     = null
}

variable "ec2_key_name" {
  description = "Optional existing EC2 Key Pair name for SSH access."
  type        = string
  default     = "linux_practice"
}

variable "ssh_cidr" {
  description = "CIDR block allowed to SSH into the EC2 instance (restrict to your IP/32 before apply)."
  type        = string
  default     = "0.0.0.0/0"
}

data "aws_vpc" "selected" {
  id = var.vpc_id
}

data "aws_internet_gateway" "selected" {
  filter {
    name   = "attachment.vpc-id"
    values = [var.vpc_id]
  }
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

resource "aws_subnet" "atlas_app" {
  vpc_id                  = data.aws_vpc.selected.id
  cidr_block              = coalesce(var.subnet_cidr, cidrsubnet(data.aws_vpc.selected.cidr_block, 4, 14))
  availability_zone       = var.availability_zone
  map_public_ip_on_launch = true

  tags = {
    Name = "atlas-enterprise-ai-subnet"
  }
}

resource "aws_route_table" "atlas_app" {
  vpc_id = data.aws_vpc.selected.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = data.aws_internet_gateway.selected.id
  }

  tags = {
    Name = "atlas-enterprise-ai-rt"
  }
}

resource "aws_route_table_association" "atlas_app" {
  subnet_id      = aws_subnet.atlas_app.id
  route_table_id = aws_route_table.atlas_app.id
}

resource "aws_security_group" "atlas_ec2" {
  name        = "atlas-enterprise-ai-ec2-sg"
  description = "Allow SSH and FastAPI traffic to Atlas Enterprise AI EC2 instance"
  vpc_id      = data.aws_vpc.selected.id

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ssh_cidr]
  }

  ingress {
    description = "FastAPI Application"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "atlas-enterprise-ai-ec2-sg"
  }
}

resource "aws_ecr_repository" "atlas_app" {
  name                 = "atlas-enterprise-ai"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Name = "atlas-enterprise-ai"
  }
}

resource "aws_ecr_lifecycle_policy" "atlas_app" {
  repository = aws_ecr_repository.atlas_app.name

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Keep last 10 images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 10
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}

resource "aws_instance" "atlas_app" {
  ami                         = data.aws_ami.ubuntu.id
  instance_type               = "t3.medium"
  subnet_id                   = aws_subnet.atlas_app.id
  vpc_security_group_ids      = [aws_security_group.atlas_ec2.id]
  associate_public_ip_address = true
  key_name                    = var.ec2_key_name

  root_block_device {
    volume_size           = 30
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  user_data = <<-EOF
    #!/bin/bash
    set -euxo pipefail
    apt-get update -y
    apt-get install -y docker.io awscli
    systemctl enable --now docker
    usermod -aG docker ubuntu || true
  EOF

  tags = {
    Name = "atlas-enterprise-ai-ec2"
  }
}

output "subnet_id" {
  description = "Created subnet ID inside the target VPC"
  value       = aws_subnet.atlas_app.id
}

output "ecr_repository_url" {
  description = "ECR repository URL for pushing Docker images"
  value       = aws_ecr_repository.atlas_app.repository_url
}

output "ec2_instance_id" {
  description = "Created EC2 instance ID"
  value       = aws_instance.atlas_app.id
}

output "ec2_public_ip" {
  description = "Public IP of the Atlas Enterprise AI EC2 instance"
  value       = aws_instance.atlas_app.public_ip
}

output "security_group_id" {
  description = "Security group ID attached to the EC2 instance"
  value       = aws_security_group.atlas_ec2.id
}
