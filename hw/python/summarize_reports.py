"""
summarize_reports.py -- turn Vivado reports into one small table for the paper.
Reads reports/impl_*.rpt (falls back to synth_*.rpt) and reports/summary.txt,
writes reports/hw_table.md and prints it.
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.normpath(os.path.join(HERE, "..", "reports"))


def read(name):
    p = os.path.join(REP, name)
    return open(p).read() if os.path.exists(p) else ""


def util(txt, names):
    for n in names:
        m = re.search(r"\|\s*" + re.escape(n) + r"\s*\|\s*([\d.]+)\s*\|", txt)
        if m:
            return m.group(1)
    return "n/a"


def power(txt, label):
    m = re.search(r"\|\s*" + re.escape(label) + r"\s*\|\s*([\d.]+)", txt)
    return m.group(1) if m else "n/a"


def main():
    stage = "impl" if read("impl_utilization.rpt") else "synth"
    u, p = read(f"{stage}_utilization.rpt"), read(f"{stage}_power.rpt")
    s = dict(l.split(None, 1) for l in read("summary.txt").splitlines() if l.strip())
    rows = [
        ("stage", stage),
        ("part", s.get("part", "see config")),
        ("LUTs", util(u, ["CLB LUTs", "Slice LUTs"])),
        ("registers", util(u, ["CLB Registers", "Slice Registers"])),
        ("DSPs", util(u, ["DSPs"])),
        ("block RAM tiles", util(u, ["Block RAM Tile"])),
        ("clock target", s.get("clock_target", "n/a")),
        ("WNS (ns)", s.get("wns_ns", "run impl")),
        ("Fmax (MHz)", s.get("fmax_mhz", "run impl")),
        ("total on-chip power (W)", power(p, "Total On-Chip Power (W)")),
        ("dynamic power (W)", power(p, "Dynamic (W)")),
    ]
    lines = ["| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    open(os.path.join(REP, "hw_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nnote: power is Vivado vectorless estimate unless a SAIF activity file was used.")


if __name__ == "__main__":
    main()
