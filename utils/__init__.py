"""Shared, side-effect-free helper modules used by every agent in src/.

Kept import-only (no executable statements at module scope) so importing
`utils` never has hidden side effects like touching /dev/shm or the GPU --
those effects only happen when a caller explicitly invokes a function.
"""
