import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from logprune import normalize_template, verify
from logprune.parser.revise import admit

TRUTH = "Killed process 26376 (httpd)."


def main():
    print("== normalization ==")
    print(normalize_template("setTodayTotalDetailSteps=<*>#7011##<*>"))

    print("== verification ==")
    for tpl in ("Killed process <*> (<*>).", "Killed process <*> <*>"):
        r = verify(tpl, TRUTH)
        print(tpl, "->", r.ok, r.reason)

    print("== literal admission ==")
    old = "Killed process <*> <*>"
    for cand in ("Killed process <*> (<*>).", "Killed process <*> (<*> from user)."):
        print(cand, "->", admit(cand, old, [TRUTH], 0.9))

    print("done")


if __name__ == "__main__":
    main()
