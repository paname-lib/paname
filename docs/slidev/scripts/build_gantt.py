# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: skip-file

"""
Generates a Mermaid Gantt chart from GitLab issues.

Effort is parsed from issue titles: (*) = 1d, (**) = 3d, (***) = 5d.
Dependencies come from "Requires #N" in descriptions.
Milestones are sequential; independent tasks within a milestone run in parallel.
"""

import os
import pickle
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# --- PATHS (self-contained, no paname dependency) ---
SCRIPT_PATH = Path(__file__).resolve().parent
SAVE_PATH = SCRIPT_PATH.parent / "public" / "mermaids"
SAVE_PATH.mkdir(exist_ok=True, parents=True)

# --- CONFIGURATION ---
load_dotenv()

PRIVATE_TOKEN = os.getenv("GITLAB_PEREN_PRIVATE_TOKEN")
GITLAB_URL = "https://code.peren.gouv.fr/"
PROJECT_ID = "135"

REGEX_DEPENDENCY = r"Requires\s+#(\d+)"
REGEX_PARENT = r"child\s+of\s+#(\d+)"
PRIORITY_LABEL = "Priority::High"

EFFORT_MAP = {1: 1, 2: 3, 3: 5}  # number of stars -> duration in days
DEFAULT_EFFORT_DAYS = 1

MILESTONE_ORDER = [
    "1. Repo initialization",
    "2. Interface d'accès modèle standardisée",
    "3. MockMIA",
    "4. MIA",
    "5. Reconstruction & AIA extraction techniques",
    "6. High level interface : CLI & Report generation",
    "7. Deployment",
    "8. More on MIAs",
]


# --- DATA LOADING (duplicated from build_dependency_graph to avoid paname import) ---


def fetch_gitlab_data(force_download=False):
    if force_download:
        try:
            if not PRIVATE_TOKEN or not PROJECT_ID:
                raise ValueError("Please set .env variables")

            import gitlab

            print("Fetching issues from GitLab...")
            gl = gitlab.Gitlab(GITLAB_URL, private_token=PRIVATE_TOKEN)
            project = gl.projects.get(PROJECT_ID)
            issues = project.issues.list(all=True)

            print("Saving on disk issues from GitLab...")
            filename = f"issues_{datetime.now().strftime('%Y-%m-%d')}.pkl"
            with open(SCRIPT_PATH / filename, "wb") as handle:
                pickle.dump(issues, handle, protocol=pickle.HIGHEST_PROTOCOL)

        except Exception as e:
            print(f"Tried to download but problem occured with exception {e}.")

    print("Loading issues from local disk...")
    pickle_files = list(SCRIPT_PATH.glob("issues_*.pkl"))
    latest_file = max(pickle_files, key=lambda x: datetime.strptime(x.name.split("_")[1].split(".")[0], "%Y-%m-%d"))

    with open(latest_file, "rb") as handle:
        issues = pickle.load(handle)

    all_issues = {}
    for issue in issues:
        iid_str = str(issue.iid)
        labels_lower = [issue_label.lower() for issue_label in issue.labels]

        double_quote = '"'
        single_quote = "'"

        all_issues[iid_str] = {
            "id": f"ticket_{iid_str}",
            "label": f"#{iid_str} {issue.title.replace(double_quote, single_quote)}",
            "state": issue.state,
            "milestone": issue.milestone["title"] if issue.milestone else "Backlog",
            "priority": (
                "priority" if any(label == PRIORITY_LABEL.lower() for label in labels_lower) else "non_priority"
            ),
            "raw_desc": issue.description or "",
            "labels": labels_lower,
        }
    return all_issues


def process_issues(all_issues):
    parent_map = {}
    child_ids = set()
    links = []

    for iid, data in all_issues.items():
        desc = data["raw_desc"]

        parent_match = re.search(REGEX_PARENT, desc, re.IGNORECASE)
        if parent_match:
            parent_iid = parent_match.group(1)
            if parent_iid in all_issues:
                if parent_iid not in parent_map:
                    parent_map[parent_iid] = []
                parent_map[parent_iid].append(iid)
                child_ids.add(iid)

        dependencies = re.findall(REGEX_DEPENDENCY, desc, re.IGNORECASE)
        for dep_iid in dependencies:
            if dep_iid in all_issues:
                links.append((f"ticket_{dep_iid}", f"ticket_{iid}"))

    milestones_map = {}
    for iid, data in all_issues.items():
        if iid in child_ids:
            continue

        m = data["milestone"]
        p = data["priority"]

        if m not in milestones_map:
            milestones_map[m] = {"priority": [], "non_priority": []}
        milestones_map[m][p].append(iid)

    return {"all_issues": all_issues, "parent_map": parent_map, "milestones_map": milestones_map, "links": links}


def save_to_md(filename, mermaid_code, title, scale=None, font_size=None):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")

        if scale is not None:
            f.write(f'\n <div class="flex justify-center transform scale-{scale} origin-top mt-5"> \n \n')

        f.write("```mermaid\n")

        if font_size is not None:
            f.write(f"%%{{init: {{'themeVariables': {{ 'fontSize': '{font_size}px'}}}}}}")

        f.write(mermaid_code)
        f.write("\n```\n")

        if scale is not None:
            f.write("\n </div> \n")

    print(f"Saved: {filename}")


# --- GANTT-SPECIFIC LOGIC ---


def parse_effort(title):
    """Extract effort from issue title. Looks for (*), (**), (***) pattern."""
    match = re.search(r"\((\*{1,3})\)", title)
    if match:
        return EFFORT_MAP.get(len(match.group(1)), DEFAULT_EFFORT_DAYS)
    return DEFAULT_EFFORT_DAYS


def sanitize_gantt_label(label):
    """Remove/replace characters that conflict with Mermaid Gantt syntax."""
    label = label.replace(":", " -")
    label = label.replace("#", "Nr.")
    label = label.replace(";", ",")
    return label.strip()


def get_leaf_tasks(iid, parent_map):
    """Recursively expand parent issues into their leaf (non-parent) children."""
    if iid in parent_map:
        leaves = []
        for child in parent_map[iid]:
            leaves.extend(get_leaf_tasks(child, parent_map))
        return leaves
    return [iid]


def generate_gantt_mermaid(data_pkg, milestone_order=None, start_date=None, include_closed=True):
    """
    Generate a Mermaid Gantt chart string.

    - Milestones are sequential (each starts after the previous one ends).
    - Within a milestone, independent tasks run in parallel.
    - Tasks with dependencies start after their deps finish.
    """
    all_issues = data_pkg["all_issues"]
    parent_map = data_pkg["parent_map"]
    milestones_map = data_pkg["milestones_map"]
    links = data_pkg["links"]

    if milestone_order is None:
        milestone_order = sorted(milestones_map.keys())
    else:
        known = [m for m in milestone_order if m in milestones_map]
        extra = [m for m in sorted(milestones_map.keys()) if m not in known and m != "Backlog"]
        milestone_order = known + extra

    if start_date is None:
        start_date = datetime.now().strftime("%Y-%m-%d")

    # Build dep map: task_id -> [task_ids it depends on]
    deps_map = {}
    for src, target in links:
        deps_map.setdefault(target, []).append(src)

    # Flatten milestones: expand parent issues into leaf children
    flat_milestones = {}
    for m_title in milestone_order:
        if m_title not in milestones_map:
            continue
        m_data = milestones_map[m_title]
        leaf_iids = []
        for iid in m_data["priority"] + m_data["non_priority"]:
            leaf_iids.extend(get_leaf_tasks(iid, parent_map))
        flat_milestones[m_title] = leaf_iids

    # Collect all task IDs that will appear in the Gantt (for filtering deps)
    all_gantt_ids = set()
    for iids in flat_milestones.values():
        for iid in iids:
            all_gantt_ids.add(all_issues[iid]["id"])

    # --- Generate Mermaid ---
    lines = ["gantt"]
    lines.append("    title Project Gantt")
    lines.append("    dateFormat YYYY-MM-DD")
    lines.append("    excludes weekends")
    lines.append("")

    prev_milestone_marker = None
    milestone_idx = 0

    for m_title in milestone_order:
        if m_title not in flat_milestones:
            continue
        task_iids = flat_milestones[m_title]
        if not task_iids:
            continue

        if not include_closed:
            task_iids = [iid for iid in task_iids if all_issues[iid]["state"] != "closed"]
            if not task_iids:
                continue

        lines.append(f"    section {m_title}")
        milestone_task_ids = []

        for iid in task_iids:
            data = all_issues[iid]
            task_id = data["id"]
            label = sanitize_gantt_label(data["label"])
            duration = parse_effort(data["label"])

            # Mermaid status tags
            status_parts = []
            if data["state"] == "closed":
                status_parts.append("done")
            elif any(l == "status::wip" for l in data.get("labels", [])):
                status_parts.append("active")
            if data.get("priority") == "priority":
                status_parts.append("crit")

            status_str = ", ".join(status_parts) + ", " if status_parts else ""

            # Explicit deps (only those present in this Gantt)
            task_deps = [d for d in deps_map.get(task_id, []) if d in all_gantt_ids]

            # Build the scheduling clause
            if task_deps:
                after_ids = list(task_deps)
                if prev_milestone_marker:
                    after_ids.append(prev_milestone_marker)
                after_str = "after " + " ".join(after_ids)
                lines.append(f"    {label} :{status_str}{task_id}, {after_str}, {duration}d")
            elif prev_milestone_marker:
                lines.append(f"    {label} :{status_str}{task_id}, after {prev_milestone_marker}, {duration}d")
            else:
                lines.append(f"    {label} :{status_str}{task_id}, {start_date}, {duration}d")

            milestone_task_ids.append(task_id)

        # Milestone end marker (use simple numeric IDs to avoid Unicode issues)
        if milestone_task_ids:
            milestone_idx += 1
            marker_id = f"ms{milestone_idx}"
            after_all = " ".join(milestone_task_ids)
            lines.append(f"    Milestone end :milestone, {marker_id}, after {after_all}, 0d")
            prev_milestone_marker = marker_id

    return "\n".join(lines)


# --- EXECUTION ---
if __name__ == "__main__":
    try:
        issues = fetch_gitlab_data(force_download=False)
        data = process_issues(issues)

        print("Generating Gantt chart...")
        gantt_code = generate_gantt_mermaid(
            data,
            milestone_order=MILESTONE_ORDER,
            start_date=datetime.now().strftime("%Y-%m-%d"),
        )
        save_to_md(SAVE_PATH / "Gantt_Chart.md", gantt_code, "Project Gantt")
        print("Done.")

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
