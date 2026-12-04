"""The TPU runtime: JAX (XLA) on Google's TPUs, imported only when a TPU backend is asked for.

JAX is an optional dependency (``pip install "idun[tpu]"``). Model code builds on this package; it never imports model
code (an import-linter contract).
"""
