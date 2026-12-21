# qix cloud images for AWS, Google Cloud and Azure. Each starts from the cloud's GPU base image (NVIDIA driver
# already installed), adds docker and the NVIDIA container toolkit when missing, pre-pulls the qix container and
# installs the boot units in files/. The image starts qix from the instance user-data (README.md).
#
#   packer init deploy/cloud-images
#   packer build -only='googlecompute.qix' -var gcp_project_id=<project> deploy/cloud-images
#
# No credentials live in this file. Each builder signs in the way its cloud's tools do (README.md, "Credentials").
# The build needs no GPU: it only installs packages and pulls a container.

packer {
  required_plugins {
    amazon = {
      source  = "github.com/hashicorp/amazon"
      version = ">= 1.3.0"
    }
    googlecompute = {
      source  = "github.com/hashicorp/googlecompute"
      version = ">= 1.1.0"
    }
    azure = {
      source  = "github.com/hashicorp/azure"
      version = ">= 2.1.0"
    }
  }
}

# ------------------------------------------------------------------------------------------------ common

variable "qix_image" {
  type        = string
  default     = "ghcr.io/iturintel/qix:0.1.4-cu12"
  description = "Container image pre-pulled into the machine image and started at boot. The default is a version tag, not :latest, so every build of this template bakes in the same container. :latest is a tag that can be moved to another build; on 2026-12-16 it pointed at an older build of 0.1.3 than 0.1.3-cu12."
}

variable "image_name_prefix" {
  type        = string
  default     = "qix"
  description = "Prefix of the machine image name; a UTC timestamp follows it."
}

# ------------------------------------------------------------------------------------------------ AWS

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "aws_ubuntu_release" {
  type        = string
  default     = "22.04"
  description = "Ubuntu release of the AWS Deep Learning Base GPU AMI to start from: 22.04 or 24.04."
  validation {
    condition     = contains(["22.04", "24.04"], var.aws_ubuntu_release)
    error_message = "The aws_ubuntu_release must be 22.04 or 24.04."
  }
}

variable "aws_instance_type" {
  type        = string
  default     = "g4dn.xlarge"
  description = "Instance type of the build machine. Any type the base AMI boots on works; no GPU is used."
}

variable "aws_volume_size_gb" {
  type    = number
  default = 150
}

variable "aws_subnet_id" {
  type        = string
  default     = ""
  description = "Subnet of the build machine; empty means the default VPC."
}

# ------------------------------------------------------------------------------------------------ Google Cloud

variable "gcp_project_id" {
  type        = string
  default     = ""
  description = "Project that builds and owns the image. Required for the googlecompute build."
}

variable "gcp_zone" {
  type    = string
  default = "us-central1-a"
}

variable "gcp_source_image_family" {
  type        = string
  default     = "common-cu129-ubuntu-2204-nvidia-580"
  description = "Deep Learning VM base image family (CUDA and the NVIDIA driver preinstalled). The qix container is built on CUDA 12.9, which needs driver 575 or later, so the family must carry driver 580 or later."
}

variable "gcp_source_image_project" {
  type    = string
  default = "deeplearning-platform-release"
}

variable "gcp_machine_type" {
  type    = string
  default = "n1-standard-4"
}

variable "gcp_accelerator_type" {
  type        = string
  default     = ""
  description = "GPU attached to the build machine, e.g. nvidia-tesla-t4. Empty: no GPU (the build needs none)."
}

variable "gcp_accelerator_count" {
  type    = number
  default = 0
}

variable "gcp_disk_size_gb" {
  type    = number
  default = 150
}

variable "gcp_image_family" {
  type        = string
  default     = "qix"
  description = "Family the new image joins, so a launch can ask for the newest qix image by family."
}

# ------------------------------------------------------------------------------------------------ Azure

variable "azure_subscription_id" {
  type        = string
  default     = ""
  description = "Subscription that builds and owns the image. Required for the azure-arm build."
}

variable "azure_resource_group" {
  type        = string
  default     = ""
  description = "Existing resource group the managed image is written to. Required for the azure-arm build."
}

variable "azure_location" {
  type    = string
  default = "eastus"
}

variable "azure_vm_size" {
  type        = string
  default     = "Standard_D4s_v5"
  description = "Size of the build machine. Any Gen2 size works; no GPU is used."
}

variable "azure_image_publisher" {
  type        = string
  default     = "microsoft-dsvm"
  description = "Marketplace image to start from: the Ubuntu HPC image carries the NVIDIA driver and CUDA."
}

variable "azure_image_offer" {
  type    = string
  default = "ubuntu-hpc"
}

variable "azure_image_sku" {
  type    = string
  default = "2204"
}

variable "azure_os_disk_size_gb" {
  type    = number
  default = 150
}

variable "azure_use_cli_auth" {
  type        = bool
  default     = true
  description = "Sign in with the Azure CLI's login (az login). false: use the build machine's managed identity."
}

# ------------------------------------------------------------------------------------------------ sources

locals {
  stamp = formatdate("YYYYMMDDhhmmss", timestamp())
  name  = "${var.image_name_prefix}-${local.stamp}"
  # Which metadata service qix-firstboot asks at boot, by builder.
  cloud_of = {
    "amazon-ebs"    = "aws"
    "googlecompute" = "google"
    "azure-arm"     = "azure"
  }
}

source "amazon-ebs" "qix" {
  region        = var.aws_region
  instance_type = var.aws_instance_type
  subnet_id     = var.aws_subnet_id == "" ? null : var.aws_subnet_id
  ssh_username  = "ubuntu"
  ami_name      = local.name
  imds_support  = "v2.0"

  source_ami_filter {
    filters = {
      name                = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu ${var.aws_ubuntu_release}) *"
      architecture        = "x86_64"
      virtualization-type = "hvm"
      root-device-type    = "ebs"
    }
    owners      = ["amazon"]
    most_recent = true
  }

  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = var.aws_volume_size_gb
    volume_type           = "gp3"
    delete_on_termination = true
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  tags = {
    Name      = local.name
    qix-image = var.qix_image
  }
}

source "googlecompute" "qix" {
  project_id              = var.gcp_project_id
  zone                    = var.gcp_zone
  source_image_family     = var.gcp_source_image_family
  source_image_project_id = [var.gcp_source_image_project]
  machine_type            = var.gcp_machine_type
  disk_size               = var.gcp_disk_size_gb
  disk_type               = "pd-balanced"
  accelerator_type        = var.gcp_accelerator_type == "" ? null : "projects/${var.gcp_project_id}/zones/${var.gcp_zone}/acceleratorTypes/${var.gcp_accelerator_type}"
  accelerator_count       = var.gcp_accelerator_count
  on_host_maintenance     = var.gcp_accelerator_count > 0 ? "TERMINATE" : "MIGRATE"
  ssh_username            = "packer"
  image_name              = local.name
  image_family            = var.gcp_image_family
  image_labels = {
    qix = "true"
  }
}

source "azure-arm" "qix" {
  use_azure_cli_auth                = var.azure_use_cli_auth
  subscription_id                   = var.azure_subscription_id
  location                          = var.azure_location
  vm_size                           = var.azure_vm_size
  os_type                           = "Linux"
  image_publisher                   = var.azure_image_publisher
  image_offer                       = var.azure_image_offer
  image_sku                         = var.azure_image_sku
  image_version                     = "latest"
  os_disk_size_gb                   = var.azure_os_disk_size_gb
  managed_image_name                = local.name
  managed_image_resource_group_name = var.azure_resource_group
  azure_tags = {
    qix-image = var.qix_image
  }
}

# ------------------------------------------------------------------------------------------------ build

build {
  sources = [
    "source.amazon-ebs.qix",
    "source.googlecompute.qix",
    "source.azure-arm.qix",
  ]

  provisioner "shell" {
    inline = ["mkdir -p /tmp/qix-image"]
  }

  provisioner "file" {
    source      = "${path.root}/files/"
    destination = "/tmp/qix-image"
  }

  provisioner "shell" {
    environment_vars = [
      "QIX_IMAGE=${var.qix_image}",
      "QIX_CLOUD=${local.cloud_of[source.type]}",
    ]
    execute_command = "chmod +x {{ .Path }}; sudo {{ .Vars }} {{ .Path }}"
    inline          = ["sh /tmp/qix-image/install.sh", "rm -rf /tmp/qix-image"]
  }

  # Azure needs the agent's deprovision step last, or the image keeps the build user and host keys.
  provisioner "shell" {
    only            = ["azure-arm.qix"]
    execute_command = "chmod +x {{ .Path }}; sudo {{ .Vars }} {{ .Path }}"
    inline          = ["/usr/sbin/waagent -force -deprovision+user && export HISTSIZE=0 && sync"]
  }
}
