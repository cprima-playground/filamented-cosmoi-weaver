"""
Cosmos I/O utilities for JSON serialization and deserialization.

Handles saving and loading cosmos data to/from JSON files.
"""

import json


def save_cosmos(cosmos, filepath):
    """
    Save cosmos data to JSON file.

    Args:
        cosmos: Cosmos data dict (must match cosmos_schema.json)
        filepath: Path to output JSON file

    Returns:
        None
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(cosmos, f, indent=2, ensure_ascii=False)


def load_cosmos(filepath):
    """
    Load cosmos data from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        dict: Cosmos data structure

    Raises:
        FileNotFoundError: If file doesn't exist
        JSONDecodeError: If file is not valid JSON
    """
    with open(filepath, "r", encoding="utf-8") as f:
        cosmos = json.load(f)

    return cosmos


def validate_cosmos(cosmos):
    """
    Validate cosmos data structure (basic validation).

    Checks for required top-level keys and basic structure.
    Does not perform full JSON schema validation.

    Args:
        cosmos: Cosmos data dict

    Returns:
        tuple: (is_valid, error_message)
            is_valid: bool - True if valid
            error_message: str - Error description if invalid, None otherwise

    """
    # Check top-level keys
    required_keys = {"metadata", "structure", "galaxies", "color_palette"}
    missing_keys = required_keys - set(cosmos.keys())

    if missing_keys:
        return False, f"Missing required keys: {missing_keys}"

    # Check metadata
    metadata_keys = {"name", "version", "generated", "seed"}
    missing_meta = metadata_keys - set(cosmos["metadata"].keys())
    if missing_meta:
        return False, f"Missing metadata keys: {missing_meta}"

    # Check structure
    structure_keys = {"field_size", "cluster_nodes", "filaments"}
    missing_struct = structure_keys - set(cosmos["structure"].keys())
    if missing_struct:
        return False, f"Missing structure keys: {missing_struct}"

    # Check galaxies is array
    if not isinstance(cosmos["galaxies"], list):
        return False, "galaxies must be an array"

    # Check each galaxy has required keys
    required_galaxy_keys = {"id", "filament_id", "initial_state", "properties", "stars"}
    for i, galaxy in enumerate(cosmos["galaxies"]):
        missing_galaxy = required_galaxy_keys - set(galaxy.keys())
        if missing_galaxy:
            return False, f"Galaxy {i} missing keys: {missing_galaxy}"

        # Check stars is array
        if not isinstance(galaxy["stars"], list):
            return False, f"Galaxy {i} stars must be an array"

        # Check each star has required keys
        required_star_keys = {"id", "offset", "luminosity", "size"}
        for j, star in enumerate(galaxy["stars"]):
            missing_star = required_star_keys - set(star.keys())
            if missing_star:
                return (
                    False,
                    f"Galaxy {i} star {j} missing keys: {missing_star}",
                )

    # Check color palette is array
    if not isinstance(cosmos["color_palette"], list):
        return False, "color_palette must be an array"

    return True, None
