import sys
import traceback

with open("erreur.txt", "w") as f:
    f.write("".join(traceback.format_exception(
        type(sys.last_value),
        sys.last_value,
        sys.last_traceback
    )))