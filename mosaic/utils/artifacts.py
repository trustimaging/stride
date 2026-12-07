
import os
from io import BytesIO
from dataclasses import dataclass
from abc import ABC, abstractmethod


__all__ = ['ArtifactConfig', 'ArtifactBackend']


@dataclass
class ArtifactConfig:
    """
    Configuration for artifact store (MinIO / S3-compatible) data persistence.

    Parameters
    ----------
    endpoint : str
        Artifact store endpoint, e.g. ``"minio.argo.svc.cluster.local:9000"`` or ``"s3.eu-west-2.amazonaws.com"``.
    access_key : str
        Access key for authentication.
    secret_key : str
        Secret key for authentication.
    bucket : str
        Bucket name for storing artifacts.
    secure : bool, optional
        Whether to use HTTPS, defaults to False.
    backend : str, optional
        Storage backend. ``'minio'`` (default) uses the MinIO Python client,
        ``'s3'`` uses the boto3 Python client.
    task_prefix : str, optional
        Object key prefix for per-task data, defaults to ``'tasks'``.
    result_prefix : str, optional
        Object key prefix for per-task and accumulated result data,
        defaults to ``'results'``.

    """
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    secure: bool = False
    backend: str = 'minio'
    task_prefix: str = 'tasks'
    result_prefix: str = 'results'

    @classmethod
    def from_env(cls, prefix='MOSAIC_ARTIFACT'):
        """
        Create an ArtifactConfig from environment variables.

        Reads ``{prefix}_ENDPOINT``, ``{prefix}_ACCESS_KEY``,
        ``{prefix}_SECRET_KEY``, ``{prefix}_BUCKET``, ``{prefix}_SECURE``,
        and ``{prefix}_BACKEND`` from the environment.

        Parameters
        ----------
        prefix : str, optional
            Environment variable prefix, defaults to ``'MOSAIC_ARTIFACT'``.

        Returns
        -------
        ArtifactConfig

        """
        backend = os.environ.get(f'{prefix}_BACKEND', 'minio')
        # MinIO's development default. For S3, no keys means boto3 uses the
        # environment's credentials, e.g. the pod's IAM role on EKS.
        default_key = None if backend == 's3' else 'minioadmin'
        return cls(
            endpoint=os.environ[f'{prefix}_ENDPOINT'],
            access_key=os.environ.get(f'{prefix}_ACCESS_KEY', default_key),
            secret_key=os.environ.get(f'{prefix}_SECRET_KEY', default_key),
            bucket=os.environ.get(f'{prefix}_BUCKET', 'stride-data'),
            secure=os.environ.get(f'{prefix}_SECURE', 'false').lower() == 'true',
            backend=backend,
        )


class ArtifactBackend(ABC):
    """
    Interface for object-store backends, e.g. MinIO or S3.
    """
    backend_name: str
    _registry: dict = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, 'backend_name'):
            ArtifactBackend._registry[cls.backend_name] = cls

    @classmethod
    def from_config(cls, config):
        """
        Dispatch ``config.backend`` to its registered class and instantiate.

        Parameters
        ----------
        config : ArtifactConfig
            Backend configuration.

        Returns
        -------
        ArtifactBackend
            Concrete backend instance ready for use.

        Raises
        ------
        ValueError
            If ``config.backend`` is not a registered backend name.

        """
        try:
            backend_cls = cls._registry[config.backend]
        except KeyError:
            raise ValueError(
                f'Unknown backend {config.backend!r},'
                f'available: {sorted(cls._registry)}'
            ) from None
        return backend_cls(config)

    @abstractmethod
    def ensure_bucket(self, bucket):
        pass

    @abstractmethod
    def put(self, bucket, key, data):
        pass

    @abstractmethod
    def get(self, bucket, key):
        pass

    @abstractmethod
    def list_keys(self, bucket, prefix):
        pass

    @abstractmethod
    def delete(self, bucket, key):
        pass

    @abstractmethod
    def exists(self, bucket, key):
        pass


class MinioBackend(ArtifactBackend):

    backend_name = 'minio'

    def __init__(self, config):
        from minio import Minio
        self._client = Minio(
            endpoint=config.endpoint,
            access_key=config.access_key,
            secret_key=config.secret_key,
            secure=config.secure
        )

    def ensure_bucket(self, bucket):
        if not self._client.bucket_exists(bucket):
            self._client.make_bucket(bucket)

    def put(self, bucket, key, data):
        buf = BytesIO(data)
        self._client.put_object(
            bucket_name=bucket,
            object_name=key,
            data=buf,
            length=len(data),
            content_type='application/octet-stream'
        )

    def get(self, bucket, key):
        response = self._client.get_object(
            bucket_name=bucket, object_name=key
        )
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def list_keys(self, bucket, prefix):
        return [
            obj.object_name for obj in self._client.list_objects(
                bucket_name=bucket, prefix=prefix, recursive=True
            )
        ]

    def delete(self, bucket, key):
        self._client.remove_object(bucket_name=bucket, object_name=key)

    def exists(self, bucket, key):
        from minio.error import S3Error  # S3 wire protocol, not AWS specific
        try:
            self._client.stat_object(bucket_name=bucket, object_name=key)
            return True
        except S3Error:
            return False


class S3Backend(ArtifactBackend):

    backend_name = 's3'

    def __init__(self, config):
        import boto3
        from botocore.config import Config
        scheme = 'https' if config.secure else 'http'
        self._client = boto3.client(
            's3',
            endpoint_url=f'{scheme}://{config.endpoint}',
            aws_access_key_id=config.access_key,
            aws_secret_access_key=config.secret_key,
            # room for parallel downloads (the gradient accumulator); boto3's default is 10
            config=Config(signature_version='s3v4', max_pool_connections=32),
        )

    def ensure_bucket(self, bucket):
        from botocore.exceptions import ClientError
        try:
            self._client.head_bucket(Bucket=bucket)
        except ClientError:
            self._client.create_bucket(Bucket=bucket)

    def put(self, bucket, key, data):
        self._client.put_object(
            Bucket=bucket,
            Key=key,
            Body=data,
            ContentType='application/octet-stream'
        )

    def get(self, bucket, key):
        response = self._client.get_object(Bucket=bucket, Key=key)
        body = response['Body']
        try:
            return body.read()
        finally:
            body.close()

    def list_keys(self, bucket, prefix):
        paginator = self._client.get_paginator('list_objects_v2')
        keys = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get('Contents', []):
                keys.append(obj['Key'])
        return keys

    def delete(self, bucket, key):
        self._client.delete_object(Bucket=bucket, Key=key)

    def exists(self, bucket, key):
        from botocore.exceptions import ClientError
        try:
            self._client.head_object(Bucket=bucket, Key=key)
            return True
        except ClientError:
            return False
