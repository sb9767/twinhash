"""OIT: the software-level object identity table runtime for TwinHash.

Tracks the existence of requested objects using hash-generated keys and
content fingerprints (see runtime.py's OITRuntime), independent of where
those objects' bytes actually reside.
"""
