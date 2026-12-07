import os
import shutil
import subprocess
import sys

from dotenv import load_dotenv

from Network_Security.Exception.exception import NetworkSecurityException
from Network_Security.logging.logger import logging

load_dotenv()


def _parse_s3_url(aws_bucket_url: str) -> tuple[str, str]:
    if not aws_bucket_url.startswith("s3://"):
        raise ValueError(f"Invalid S3 URL (expected s3://bucket/prefix): {aws_bucket_url}")
    bucket_and_prefix = aws_bucket_url[5:].strip("/")
    bucket_name, _, prefix = bucket_and_prefix.partition("/")
    if not bucket_name:
        raise ValueError(f"Missing S3 bucket name in URL: {aws_bucket_url}")
    return bucket_name, prefix


class S3Sync:
    """Synchronize local directories with an Amazon S3 bucket via AWS CLI or boto3."""

    def sync_folder_to_s3(self, folder: str, aws_bucket_url: str) -> None:
        try:
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"Local folder does not exist: {folder}")

            if shutil.which("aws") is not None:
                command = ["aws", "s3", "sync", folder, aws_bucket_url]
                logging.info(f"Syncing local folder to S3 via AWS CLI: {' '.join(command)}")
                result = subprocess.run(command, check=True, capture_output=True, text=True)
                if result.stdout:
                    logging.info(result.stdout.strip())
                return

            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError(
                    "Neither AWS CLI ('aws') nor 'boto3' is installed. "
                    "Install AWS CLI or run 'pip install boto3' and configure AWS credentials."
                ) from exc

            bucket_name, prefix = _parse_s3_url(aws_bucket_url)
            s3_client = boto3.client("s3")
            for root, _, files in os.walk(folder):
                for filename in files:
                    local_path = os.path.join(root, filename)
                    rel_path = os.path.relpath(local_path, folder).replace("\\", "/")
                    s3_key = f"{prefix}/{rel_path}" if prefix else rel_path
                    s3_client.upload_file(local_path, bucket_name, s3_key)
            logging.info(f"Synced '{folder}' to '{aws_bucket_url}' via boto3")
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def sync_folder_from_s3(self, folder: str, aws_bucket_url: str) -> None:
        try:
            os.makedirs(folder, exist_ok=True)
            if shutil.which("aws") is not None:
                command = ["aws", "s3", "sync", aws_bucket_url, folder]
                logging.info(f"Syncing S3 folder to local via AWS CLI: {' '.join(command)}")
                result = subprocess.run(command, check=True, capture_output=True, text=True)
                if result.stdout:
                    logging.info(result.stdout.strip())
                return

            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError(
                    "Neither AWS CLI ('aws') nor 'boto3' is installed. "
                    "Install AWS CLI or run 'pip install boto3' and configure AWS credentials."
                ) from exc

            bucket_name, prefix = _parse_s3_url(aws_bucket_url)
            s3_client = boto3.client("s3")
            paginator = s3_client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    rel_path = key[len(prefix):].lstrip("/") if prefix else key
                    if not rel_path:
                        continue
                    local_path = os.path.join(folder, rel_path)
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    s3_client.download_file(bucket_name, key, local_path)
            logging.info(f"Synced '{aws_bucket_url}' to '{folder}' via boto3")
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
