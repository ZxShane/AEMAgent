import os
import tempfile
import uuid

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_TEMP_DIR = os.path.join(PROJECT_ROOT, "tmp")


def configure_project_temp() -> str:
    os.makedirs(PROJECT_TEMP_DIR, exist_ok=True)
    os.environ["TMPDIR"] = PROJECT_TEMP_DIR
    os.environ["TEMP"] = PROJECT_TEMP_DIR
    os.environ["TMP"] = PROJECT_TEMP_DIR
    tempfile.tempdir = PROJECT_TEMP_DIR
    return PROJECT_TEMP_DIR


def project_temp_path(prefix: str = "tmp-", suffix: str = "") -> str:
    configure_project_temp()
    return os.path.join(PROJECT_TEMP_DIR, f"{prefix}{uuid.uuid4().hex}{suffix}")


configure_project_temp()
