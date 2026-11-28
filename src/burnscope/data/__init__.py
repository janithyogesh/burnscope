"""Data files bundled with burnscope, such as the default price list."""

from importlib.resources import as_file, files

from burnscope.pricing import PricingTable, load_pricing

DEFAULT_PRICING_FILE = "pricing.yaml"


def load_default_pricing() -> PricingTable:
    """Load the price list that ships inside the burnscope package."""
    with as_file(files(__name__) / DEFAULT_PRICING_FILE) as path:
        return load_pricing(path)
