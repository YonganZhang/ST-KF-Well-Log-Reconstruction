"""Extract LAS header mnemonics, units and identifiers."""

import re


def header(data):
    h = data[:45000].decode("latin1").upper()

    def attr(k):
        match = re.search(r"(?m)^\s*" + k + r"\s*\.([^\s]*)[ \t]+([^:\r\n]*)", h)
        return match.group(2).strip() if match else ""

    fields = re.split("(?m)^\s*~C", h, maxsplit=1)
    curve = fields[1].split("~")[0] if len(fields) == 2 else ""
    cols = re.findall(r"(?m)^\s*([\w:]+)\s*\.([^\s]*)", curve)
    return dict(
        api=attr("API"),
        uwi=attr("UWI"),
        well=attr("WELL"),
        county=attr("CNTY"),
        state=attr("STAT"),
        step=attr("STEP"),
        curves=" ".join(a + "." + b for a, b in cols),
        wrap=attr("WRAP"),
    )
