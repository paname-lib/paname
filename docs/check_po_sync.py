# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Check that the French gettext catalogs are in sync with their .pot templates.

Regenerate the templates first — either ``uv run poe docs-i18n`` (which also
refreshes the catalogs) or, templates only,
``cd docs && uv run --no-sync sphinx-build -q -b gettext source build/pot`` —
then run:

    uv run --no-sync python docs/check_po_sync.py

Every catalog in ``docs/source/locale/fr/LC_MESSAGES`` is compared against
its template in ``docs/build/pot``: each ``msgid`` and its ``python-*``
flags must be present on both sides, with no extras on either side. The
``generated``, ``examples``, ``api`` and ``changelog`` catalogs are
intentionally left untranslated and are skipped. Exits non-zero on drift.
"""

from pathlib import Path

from babel.messages.pofile import read_po


DOCS = Path(__file__).resolve().parent
POT = DOCS / "build" / "pot"
PO = DOCS / "source" / "locale" / "fr" / "LC_MESSAGES"
SKIP = {"generated", "examples", "api", "changelog"}


def _entries(path: Path) -> dict[str, frozenset[str]]:
    catalog = read_po(path.open(encoding="utf-8"))
    # ``message.id`` is a tuple for plural messages, which documentation catalogs never contain.
    return {str(message.id): frozenset(message.flags) for message in catalog if message.id}


def main() -> int:
    if not POT.is_dir():
        raise SystemExit(
            "no .pot templates in docs/build/pot; regenerate them first "
            "(cd docs && uv run --no-sync sphinx-build -q -b gettext source build/pot)"
        )
    ok = True
    for po_file in sorted(PO.glob("*.po")):
        if po_file.stem in SKIP:
            continue
        pot = _entries(POT / f"{po_file.stem}.pot")
        po = _entries(po_file)
        missing = set(pot) - set(po)
        extra = set(po) - set(pot)
        flag_mismatch = {mid: (pot[mid], po[mid]) for mid in set(pot) & set(po) if pot[mid] != po[mid]}
        bad = missing or extra or flag_mismatch
        ok = ok and not bad
        print(f"{po_file.stem}: {len(po)} msgids {'DRIFT' if bad else 'OK'}")
        for mid in sorted(missing):
            print(f"   MISSING: {mid!r}")
        for mid in sorted(extra):
            print(f"   EXTRA:   {mid!r}")
        for mid, (flags_pot, flags_po) in sorted(flag_mismatch.items()):
            print(f"   FLAGS:   {mid!r}: pot={sorted(flags_pot)} po={sorted(flags_po)}")
    print("RESULT:", "SYNC OK" if ok else "DRIFT DETECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
