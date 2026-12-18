"""Find saved runs. A run folder is runs/<model>_<tag>_s<seed>; its group is <model>_<tag>."""
import re
from pathlib import Path


def group_of(run_id):
    return re.sub(r"_s\d+$", "", run_id)


def runs_in_group(group, need="phone.npz"):
    return sorted(p.name for p in Path("runs").glob(f"{group}_s*")
                  if group_of(p.name) == group and (p / need).exists())


def all_groups(need="phone.npz"):
    return sorted({group_of(p.parent.name) for p in Path("runs").glob(f"*/{need}")})
