"""Search terms per class, shared by the fetch scripts."""

CLASSES = ["fork", "spoon", "knife", "ladle", "spatula", "tongs",
           "peeler", "grater", "rolling_pin", "scissors", "garlic_press"]

QUERIES = {
    "fork": ["fork cutlery", "dinner fork"],
    "spoon": ["spoon"],
    "knife": ["kitchen knife"],
    "ladle": ["ladle"],
    "spatula": ["kitchen spatula", "spatula"],
    "tongs": ["kitchen tongs", "tongs"],
    "peeler": ["vegetable peeler", "potato peeler"],
    "grater": ["grater"],
    "rolling_pin": ["rolling pin"],
    "scissors": ["scissors"],
    "garlic_press": ["garlic press"],
}

# Second pass (fetch_commons.py --extra) for classes where the first pass gave few useful images:
# other names for the same tool, mostly German and French.
EXTRA_QUERIES = {
    "garlic_press": ["Knoblauchpresse", "presse-ail", "garlic crusher"],
    "peeler": ["Sparschäler", "Kartoffelschäler", "économe cuisine", "peeler kitchen"],
    "tongs": ["Grillzange", "Küchenzange", "salad tongs", "barbecue tongs", "serving tongs"],
}

USER_AGENT = ("kitchen-tools-domain-shift/0.1 (DSSC5113 student project; "
              "https://github.com/Kombokonina/kitchen-tools-domain-shift)")

# Only Wikimedia Commons is used. Openverse stopped anonymous access after 10 requests
# (429, retry after 24 h), so its 165 fork images are ignored.
USED_SOURCES = {"wikimedia_commons"}

META_FIELDS = ["class", "query", "source", "id", "title", "creator", "license",
               "license_url", "landing_url", "image_url", "category",
               "width", "height", "file", "status"]
