import hashlib
import base64

import pandas as pd


def label_hash(labels: tuple) -> str:
    """
    Creates a human-readable and collision-resistant hash string for a tuple.

    This function generates a unique, filename-safe label from a tuple of
    digits or strings. The output is a hybrid string in the format `prefix_suffix`,
    designed to be both easily identifiable by a human and computationally unique.

    The structure consists of:
    1.  **Prefix**: The first 10 characters of the concatenated labels
    2.  **Suffix**: A URL-safe Base64 encoding of the first 8 bytes (64 bits)
        of a SHA-256 hash of the entire label string. 
    """
    non_nan_numbers = len(set(label for label in labels if not pd.isna(label)))
    label_str = "".join(map(str, labels))
    prefix = label_str[:10]
    hash_obj = hashlib.sha256(label_str.encode()).digest()
    base64_suffix = base64.urlsafe_b64encode(hash_obj[:8]).decode('utf-8').rstrip('=')
    return f"{non_nan_numbers}_{prefix}_{base64_suffix}"