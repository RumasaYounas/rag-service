"""Test setup. Points the app at a throwaway data folder before any app module reads settings."""
import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="rag-test-")
