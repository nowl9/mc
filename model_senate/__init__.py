"""A senate of AI models: many draft, rivals vote, a court reviews, and a human holds the veto. See README.md."""

import sys

if sys.version_info < (3, 12):  # before an older Python stumbles over the syntax of the other files
    sys.exit("The senate needs Python 3.12 or newer, and this is %d.%d. Get a newer one from "
             "https://www.python.org/downloads/" % sys.version_info[:2])
