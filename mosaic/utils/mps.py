
import os
import shutil
import tempfile
import warnings
import subprocess

from .at_exit import at_exit


__all__ = ['start_mps']


def start_mps():
    """
    Start an NVIDIA MPS control daemon on this node, if one is not running yet.

    Without MPS, processes that share a GPU take turns on it. With MPS their kernels
    run at the same time, which matters when there are several workers per GPU.

    Child processes (the workers) inherit ``CUDA_MPS_PIPE_DIRECTORY`` and
    ``CUDA_MPS_LOG_DIRECTORY``. If they are not set, a per-job directory in the temporary
    directory (``TMPDIR``, or ``/tmp``) is used,
    so that jobs that share a node do not share a daemon. The daemon is stopped when this
    process exits, but only if this process started it.

    Returns
    -------
    bool
        Whether MPS is available on this node.

    """
    if shutil.which('nvidia-cuda-mps-control') is None:
        warnings.warn('MPS requested, but nvidia-cuda-mps-control was not found')
        return False

    job_id = os.environ.get('SLURM_JOB_ID') or str(os.getpid())
    tmp_dir = tempfile.gettempdir()  # honours TMPDIR
    pipe_dir = os.environ.setdefault('CUDA_MPS_PIPE_DIRECTORY',
                                     os.path.join(tmp_dir, 'mosaic-mps-pipe-%s' % job_id))
    log_dir = os.environ.setdefault('CUDA_MPS_LOG_DIRECTORY',
                                    os.path.join(tmp_dir, 'mosaic-mps-log-%s' % job_id))

    if os.path.exists(os.path.join(pipe_dir, 'control')):
        return True

    os.makedirs(pipe_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    result = subprocess.run(['nvidia-cuda-mps-control', '-d'], capture_output=True, text=True)
    if result.returncode != 0:
        warnings.warn('Could not start MPS: %s' % (result.stderr.strip() or result.stdout.strip()))
        return False

    def stop_mps():
        subprocess.run(['nvidia-cuda-mps-control'], input='quit\n', text=True,
                       capture_output=True, timeout=30)

    at_exit.add(stop_mps)

    return True
